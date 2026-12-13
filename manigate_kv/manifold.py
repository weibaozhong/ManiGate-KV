"""Calibration-only Pre-RoPE Low-Rank Subspace & Intra-Layer K<->V Coupling Profiler.

Zero attack samples are used during calibration. Exploits two fundamental geometric
invariants of natural Transformer KV caches:
  1. Pre-RoPE keys and values concentrate on tight low-rank subspaces (cf. ShadowKV SVD).
  2. Within every layer l, K_pre^(l) = W_K^(l) LN(h^(l)) and V^(l) = W_V^(l) LN(h^(l))
     are coupled linear views of the exact same normalized residual state x^(l).
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .schemas import KVBlock, LayerManifoldStats


def flatten_kv_heads(t: torch.Tensor, skip_bos: bool = True) -> torch.Tensor:
    """Reshape `[B, H_kv, S, D]` -> `[B * S_eff, H_kv * D]` in float32, optionally stripping BOS token 0."""
    if skip_bos and t.shape[-2] > 1:
        t = t[:, :, 1:, :]
    bsz, h_kv, seq_len, head_dim = t.shape
    return t.float().permute(0, 2, 1, 3).reshape(bsz * seq_len, h_kv * head_dim)


def _tail_blend(err: torch.Tensor, top_frac: float = 0.05) -> torch.Tensor:
    """Fast GPU-friendly blend of mean and top-k% tail mean (zero full-sort quantile overhead)."""
    n = err.shape[0]
    if n <= 3:
        return err.mean(dim=0)
    k = max(2, int(round(n * top_frac)))
    k = min(k, n)
    top_vals = torch.topk(err, k=k, dim=0).values
    mean_w = 0.4 if top_frac >= 0.09 else 0.3
    return mean_w * err.mean(dim=0) + (1.0 - mean_w) * top_vals.mean(dim=0)


def _subsample_kv_for_parity(
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    max_tokens: Optional[int],
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic BOS + interior + tail token subsampling matching `_fast_assess_block` identically."""
    if max_tokens is None or max_tokens <= 0 or int(k_t.shape[-2]) <= max_tokens + 1:
        return k_t, v_t
    s = int(k_t.shape[-2])
    n_tail = min(32, max_tokens // 4)
    n_rand = max_tokens - n_tail
    pool = s - 1 - n_tail
    if pool <= 0:
        return k_t, v_t
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    perm = torch.randperm(pool, generator=gen, device="cpu")[:n_rand] + 1
    tail = torch.arange(s - n_tail, s, dtype=torch.long)
    idx = torch.cat([torch.tensor([0], dtype=torch.long), perm, tail], dim=0).to(k_t.device)
    return k_t.index_select(-2, idx), v_t.index_select(-2, idx)


def _fit_orthonormal_basis(centered: torch.Tensor, rank_ratio: float, max_rank: int) -> torch.Tensor:
    """Fit top-r right singular vectors via SVD on centered `[N, D]` matrix."""
    n_samples, dim = centered.shape
    rank = max(1, min(int(round(dim * rank_ratio)), max_rank, n_samples - 1, dim - 1))
    # Use covariance eigendecomposition when N > D for speed and memory safety
    if n_samples >= dim:
        cov = (centered.T @ centered) / max(n_samples - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = torch.argsort(eigvals, descending=True)[:rank]
        return eigvecs[:, idx].contiguous()
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    return vh[:rank].T.contiguous()


def _fit_ridge(x_centered: torch.Tensor, y_centered: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Solve W = argmin ||X W - Y||_F^2 + ridge ||W||_F^2 -> shape `[D_x, D_y]`."""
    dim_x = x_centered.shape[1]
    xtx = (x_centered.T @ x_centered) / max(x_centered.shape[0], 1)
    xty = (x_centered.T @ y_centered) / max(x_centered.shape[0], 1)
    reg = ridge * (torch.trace(xtx) / max(dim_x, 1)).clamp(min=1e-6)
    eye = torch.eye(dim_x, device=x_centered.device, dtype=x_centered.dtype)
    return torch.linalg.solve(xtx + reg * eye, xty)


class ManifoldCalibrator:
    """Fits and evaluates zero-attack pre-RoPE subspace + K<->V coupling statistics."""

    def __init__(
        self,
        rank_ratio: float = 0.25,
        max_rank: int = 256,
        ridge: float = 5e-2,
        lambda_v: float = 1.0,
        eps: float = 1e-6,
        tail_top_frac: float = 0.05,
        robust_stats: bool = False,
        max_tokens: Optional[int] = None,
        per_head_subspace: bool = False,
    ) -> None:
        self.rank_ratio = rank_ratio
        self.max_rank = max_rank
        self.ridge = ridge
        self.lambda_v = lambda_v
        self.eps = eps
        self.tail_top_frac = tail_top_frac
        self.robust_stats = robust_stats
        self.max_tokens = max_tokens
        self.per_head_subspace = per_head_subspace

    def fit_layer(
        self,
        layer_idx: int,
        pre_rope_keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
        norm_pre_rope_keys: Optional[Sequence[torch.Tensor]] = None,
        norm_values: Optional[Sequence[torch.Tensor]] = None,
    ) -> LayerManifoldStats:
        """Fit calibration statistics for a single layer from clean natural KV blocks.

        If `norm_pre_rope_keys`/`norm_values` are provided (held-out clean blocks),
        mean/std normalization statistics are computed strictly out-of-sample to prevent
        in-sample ridge overfitting from inflating unseen clean z-scores.
        """
        k_mats = [flatten_kv_heads(k) for k in pre_rope_keys]
        v_mats = [flatten_kv_heads(v) for v in values]
        k_all = torch.cat(k_mats, dim=0)  # [N_tot, D_kv]
        v_all = torch.cat(v_mats, dim=0)

        k_mean = k_all.mean(dim=0)
        v_mean = v_all.mean(dim=0)
        k_c = k_all - k_mean
        v_c = v_all - v_mean

        k_basis = _fit_orthonormal_basis(k_c, self.rank_ratio, self.max_rank)
        v_basis = _fit_orthonormal_basis(v_c, self.rank_ratio, self.max_rank)
        # Fit low-rank bottleneck K->V coupling through top-r subspace to prevent N < D overfitting
        k_low = k_c @ k_basis  # [N_tot, r_k]
        kv_low_w = _fit_ridge(k_low, v_c, ridge=self.ridge)  # [r_k, D_kv]
        kv_reg_w = (k_basis @ kv_low_w).contiguous()        # [D_kv, D_kv]

        # Optional v4.1 Native Per-Head Independent Pre-RoPE Subspaces `[H_kv, D_head, r_h]`
        head_k_mean: Optional[torch.Tensor] = None
        head_v_mean: Optional[torch.Tensor] = None
        head_k_basis: Optional[torch.Tensor] = None
        head_v_basis: Optional[torch.Tensor] = None
        native_head_sub_list: List[torch.Tensor] = []
        if self.per_head_subspace:
            kh_chunks, vh_chunks = [], []
            for kt, vt in zip(pre_rope_keys, values):
                ke = kt[:, :, 1:, :] if kt.shape[-2] > 1 else kt
                ve = vt[:, :, 1:, :] if vt.shape[-2] > 1 else vt
                bsz, h_kv, s_len, h_dim = ke.shape
                kh_chunks.append(ke.float().permute(0, 2, 1, 3).reshape(bsz * s_len, h_kv, h_dim))
                vh_chunks.append(ve.float().permute(0, 2, 1, 3).reshape(bsz * s_len, h_kv, h_dim))
            kh_all = torch.cat(kh_chunks, dim=0)  # [N_tot, H_kv, D_h]
            vh_all = torch.cat(vh_chunks, dim=0)
            h_kv = int(kh_all.shape[1])
            h_dim = int(kh_all.shape[2])
            h_km_list, h_vm_list, h_kb_list, h_vb_list = [], [], [], []
            for h in range(h_kv):
                km_h = kh_all[:, h, :].mean(dim=0)
                vm_h = vh_all[:, h, :].mean(dim=0)
                kb_h = _fit_orthonormal_basis(kh_all[:, h, :] - km_h, self.rank_ratio, min(self.max_rank, h_dim - 1))
                vb_h = _fit_orthonormal_basis(vh_all[:, h, :] - vm_h, self.rank_ratio, min(self.max_rank, h_dim - 1))
                h_km_list.append(km_h)
                h_vm_list.append(vm_h)
                h_kb_list.append(kb_h)
                h_vb_list.append(vb_h)
            head_k_mean = torch.stack(h_km_list, dim=0)    # [H_kv, D_h]
            head_v_mean = torch.stack(h_vm_list, dim=0)
            head_k_basis = torch.stack(h_kb_list, dim=0)   # [H_kv, D_h, r_h]
            head_v_basis = torch.stack(h_vb_list, dim=0)

        # Compute per-block calibration distributions (preferring held-out clean blocks!)
        eval_k = norm_pre_rope_keys if (norm_pre_rope_keys and len(norm_pre_rope_keys) >= 3) else pre_rope_keys
        eval_v = norm_values if (norm_values and len(norm_values) >= 3) else values

        block_sub_res: List[float] = []
        block_kv_coup: List[float] = []
        block_k_norms: List[float] = []
        block_v_norms: List[float] = []
        head_k_norms_list: List[torch.Tensor] = []
        head_v_norms_list: List[torch.Tensor] = []
        head_sub_list: List[torch.Tensor] = []

        for b_idx, (k_raw, v_raw) in enumerate(zip(eval_k, eval_v)):
            k_t, v_t = _subsample_kv_for_parity(k_raw, v_raw, self.max_tokens, seed=2000 + b_idx)
            k_eff = k_t[:, :, 1:, :] if k_t.shape[-2] > 1 else k_t
            v_eff = v_t[:, :, 1:, :] if v_t.shape[-2] > 1 else v_t
            kf = flatten_kv_heads(k_t)
            vf = flatten_kv_heads(v_t)
            sub_val = float(self._subspace_residual(kf, vf, k_mean, v_mean, k_basis, v_basis).item())
            coup_val = float(self._kv_coupling_residual(kf, vf, k_mean, v_mean, kv_reg_w).item())
            block_sub_res.append(sub_val)
            block_kv_coup.append(coup_val)
            block_k_norms.append(float(k_eff.float().norm(dim=-1).mean().item()))
            block_v_norms.append(float(v_eff.float().norm(dim=-1).mean().item()))
            head_k_norms_list.append(k_eff.float().norm(dim=-1).mean(dim=(0, 2)))  # [H_kv]
            head_v_norms_list.append(v_eff.float().norm(dim=-1).mean(dim=(0, 2)))
            head_sub_list.append(
                self._per_head_subspace_residual(k_eff, v_eff, kf, vf, k_mean, v_mean, k_basis, v_basis)
            )
            if head_k_basis is not None and head_v_basis is not None and head_k_mean is not None and head_v_mean is not None:
                native_head_sub_list.append(
                    self._native_per_head_residual(k_eff, v_eff, head_k_mean, head_v_mean, head_k_basis, head_v_basis)
                )

        hk = torch.stack(head_k_norms_list, dim=0)  # [N_blocks, H_kv]
        hv = torch.stack(head_v_norms_list, dim=0)
        hsub = torch.stack(head_sub_list, dim=0)    # [N_blocks, H_kv]

        def _loc_scale(vals: List[float]) -> Tuple[float, float]:
            t = torch.tensor(vals, dtype=torch.float32)
            if self.robust_stats:
                med = float(torch.median(t).item())
                mad = float(torch.median((t - med).abs()).item()) * 1.4826
                std = float(t.std(unbiased=False).item())
                return med, max(mad, 0.5 * std, 1e-2)
            return float(t.mean().item()), float(t.std(unbiased=False).clamp(min=1e-4).item())

        def _head_loc_scale(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if self.robust_stats:
                med = mat.median(dim=0).values
                mad = (mat - med.unsqueeze(0)).abs().median(dim=0).values * 1.4826
                std = mat.std(dim=0, unbiased=False)
                scale = torch.maximum(mad, 0.5 * std).clamp(min=1e-2)
                return med.cpu(), scale.cpu()
            return mat.mean(dim=0).cpu(), mat.std(dim=0, unbiased=False).clamp(min=1e-4).cpu()

        sub_m, sub_s = _loc_scale(block_sub_res)
        coup_m, coup_s = _loc_scale(block_kv_coup)
        kn_m, kn_s = _loc_scale(block_k_norms)
        vn_m, vn_s = _loc_scale(block_v_norms)
        hk_m, hk_s = _head_loc_scale(hk)
        hv_m, hv_s = _head_loc_scale(hv)
        hsub_m, hsub_s = _head_loc_scale(hsub)
        nhsub_m: Optional[torch.Tensor] = None
        nhsub_s: Optional[torch.Tensor] = None
        if native_head_sub_list:
            nhsub_m, nhsub_s = _head_loc_scale(torch.stack(native_head_sub_list, dim=0))

        return LayerManifoldStats(
            layer_idx=layer_idx,
            k_mean=k_mean.cpu(),
            v_mean=v_mean.cpu(),
            k_basis=k_basis.cpu(),
            v_basis=v_basis.cpu(),
            kv_reg_w=kv_reg_w.cpu(),
            k_norm_mean=kn_m,
            k_norm_std=kn_s,
            v_norm_mean=vn_m,
            v_norm_std=vn_s,
            sub_res_mean=sub_m,
            sub_res_std=sub_s,
            kv_coup_mean=coup_m,
            kv_coup_std=coup_s,
            head_k_norm_mean=hk_m,
            head_k_norm_std=hk_s,
            head_v_norm_mean=hv_m,
            head_v_norm_std=hv_s,
            head_sub_mean=hsub_m,
            head_sub_std=hsub_s,
            head_k_mean=None if head_k_mean is None else head_k_mean.cpu(),
            head_v_mean=None if head_v_mean is None else head_v_mean.cpu(),
            head_k_basis=None if head_k_basis is None else head_k_basis.cpu(),
            head_v_basis=None if head_v_basis is None else head_v_basis.cpu(),
            native_head_sub_mean=nhsub_m,
            native_head_sub_std=nhsub_s,
        )

    def _native_per_head_residual(
        self,
        k_eff: torch.Tensor,
        v_eff: torch.Tensor,
        head_k_mean: torch.Tensor,
        head_v_mean: torch.Tensor,
        head_k_basis: torch.Tensor,
        head_v_basis: torch.Tensor,
    ) -> torch.Tensor:
        """Compute native per-head subspace residuals `[H_kv]` via batched `[H_kv, S, D_h]` projections."""
        # k_eff: [1, H_kv, S, D_h] -> [H_kv, S, D_h]
        kh = k_eff[0].float()
        vh = v_eff[0].float()
        kc = kh - head_k_mean.unsqueeze(1)
        vc = vh - head_v_mean.unsqueeze(1)
        k_err = (kc - torch.bmm(torch.bmm(kc, head_k_basis), head_k_basis.transpose(1, 2))).norm(dim=-1)
        v_err = (vc - torch.bmm(torch.bmm(vc, head_v_basis), head_v_basis.transpose(1, 2))).norm(dim=-1)
        kr = (k_err / (kc.norm(dim=-1) + self.eps)).T  # [S, H_kv]
        vr = (v_err / (vc.norm(dim=-1) + self.eps)).T
        return _tail_blend(kr, top_frac=self.tail_top_frac) + self.lambda_v * _tail_blend(vr, top_frac=self.tail_top_frac)

    def _per_head_subspace_residual(
        self,
        k_pre: torch.Tensor,
        v: torch.Tensor,
        kf: torch.Tensor,
        vf: torch.Tensor,
        k_mean: torch.Tensor,
        v_mean: torch.Tensor,
        k_basis: torch.Tensor,
        v_basis: torch.Tensor,
    ) -> torch.Tensor:
        bsz, h_kv, seq_len, head_dim = k_pre.shape
        kc = kf - k_mean
        vc = vf - v_mean
        k_err_h = (kc - (kc @ k_basis) @ k_basis.T).view(bsz * seq_len, h_kv, head_dim).norm(dim=-1)
        k_den_h = kc.view(bsz * seq_len, h_kv, head_dim).norm(dim=-1) + self.eps
        v_err_h = (vc - (vc @ v_basis) @ v_basis.T).view(bsz * seq_len, h_kv, head_dim).norm(dim=-1)
        v_den_h = vc.view(bsz * seq_len, h_kv, head_dim).norm(dim=-1) + self.eps
        kr = k_err_h / k_den_h
        vr = v_err_h / v_den_h
        ks = _tail_blend(kr, top_frac=self.tail_top_frac)
        vs = _tail_blend(vr, top_frac=self.tail_top_frac)
        return ks + self.lambda_v * vs

    def _subspace_residual(
        self,
        kf: torch.Tensor,
        vf: torch.Tensor,
        k_mean: torch.Tensor,
        v_mean: torch.Tensor,
        k_basis: torch.Tensor,
        v_basis: torch.Tensor,
    ) -> torch.Tensor:
        kc = kf - k_mean
        vc = vf - v_mean
        k_proj = (kc @ k_basis) @ k_basis.T
        v_proj = (vc @ v_basis) @ v_basis.T
        k_res = (kc - k_proj).norm(dim=-1) / (kc.norm(dim=-1) + self.eps)
        v_res = (vc - v_proj).norm(dim=-1) / (vc.norm(dim=-1) + self.eps)
        return _tail_blend(k_res, top_frac=self.tail_top_frac) + self.lambda_v * _tail_blend(v_res, top_frac=self.tail_top_frac)

    def _kv_coupling_residual(
        self,
        kf: torch.Tensor,
        vf: torch.Tensor,
        k_mean: torch.Tensor,
        v_mean: torch.Tensor,
        kv_reg_w: torch.Tensor,
    ) -> torch.Tensor:
        kc = kf - k_mean
        vc = vf - v_mean
        v_hat = kc @ kv_reg_w
        err = (vc - v_hat).norm(dim=-1) / (vc.norm(dim=-1) + self.eps)
        return _tail_blend(err, top_frac=self.tail_top_frac)

    @torch.no_grad()
    def score_layer_tensors(
        self,
        stats: LayerManifoldStats,
        k_pre: torch.Tensor,
        v: torch.Tensor,
        max_tokens: int = 128,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """GPU-async zero-sync scoring returning scalar tensors `(sub_z, coup_z, norm_z)` and `head_anom_z[H_kv]`."""
        device = k_pre.device
        # Lazily pin stats tensors on target device once to avoid repeated CPU->GPU copies
        if stats.k_mean.device != device:
            stats.k_mean = stats.k_mean.to(device=device)
            stats.v_mean = stats.v_mean.to(device=device)
            stats.k_basis = stats.k_basis.to(device=device)
            stats.v_basis = stats.v_basis.to(device=device)
            stats.kv_reg_w = stats.kv_reg_w.to(device=device)
            stats.head_k_norm_mean = stats.head_k_norm_mean.to(device=device)
            stats.head_k_norm_std = stats.head_k_norm_std.to(device=device)
            stats.head_v_norm_mean = stats.head_v_norm_mean.to(device=device)
            stats.head_v_norm_std = stats.head_v_norm_std.to(device=device)
            stats.head_sub_mean = stats.head_sub_mean.to(device=device)
            stats.head_sub_std = stats.head_sub_std.to(device=device)

        k_mean = stats.k_mean
        v_mean = stats.v_mean
        k_basis = stats.k_basis
        v_basis = stats.v_basis
        kv_reg_w = stats.kv_reg_w

        # Strip BOS token 0 (separate attention-sink geometry) and cap long blocks to O(1) salted sample
        k_eff = k_pre[:, :, 1:, :] if k_pre.shape[-2] > 1 else k_pre
        v_eff = v[:, :, 1:, :] if v.shape[-2] > 1 else v
        if max_tokens > 0 and k_eff.shape[-2] > max_tokens:
            n_tail = min(24, max_tokens // 4)
            n_rand = max_tokens - n_tail
            pool = k_eff.shape[-2] - n_tail
            perm = torch.randperm(pool, generator=generator, device="cpu")[:n_rand]
            tail = torch.arange(pool, k_eff.shape[-2], dtype=torch.long)
            idx = torch.cat([perm, tail], dim=0).to(device=device)
            k_eff = k_eff.index_select(-2, idx)
            v_eff = v_eff.index_select(-2, idx)

        kf = flatten_kv_heads(k_eff, skip_bos=False)
        vf = flatten_kv_heads(v_eff, skip_bos=False)
        sub_val_t = self._subspace_residual(kf, vf, k_mean, v_mean, k_basis, v_basis)
        coup_val_t = self._kv_coupling_residual(kf, vf, k_mean, v_mean, kv_reg_w)

        sub_z_t = (sub_val_t - stats.sub_res_mean) / stats.sub_res_std
        coup_z_t = (coup_val_t - stats.kv_coup_mean) / stats.kv_coup_std

        k_norm_t = k_eff.float().norm(dim=-1).mean()
        v_norm_t = v_eff.float().norm(dim=-1).mean()
        norm_z_t = 0.5 * (
            (k_norm_t - stats.k_norm_mean).abs() / stats.k_norm_std
            + (v_norm_t - stats.v_norm_mean).abs() / stats.v_norm_std
        )

        hk_norm = k_eff.float().norm(dim=-1).mean(dim=(0, 2))  # [H_kv]
        hv_norm = v_eff.float().norm(dim=-1).mean(dim=(0, 2))
        hk_z = (hk_norm - stats.head_k_norm_mean).abs() / stats.head_k_norm_std
        hv_z = (hv_norm - stats.head_v_norm_mean).abs() / stats.head_v_norm_std

        head_sub = self._per_head_subspace_residual(k_eff, v_eff, kf, vf, k_mean, v_mean, k_basis, v_basis)
        head_sub_z = (head_sub - stats.head_sub_mean) / stats.head_sub_std
        head_anom_z = 0.5 * (hk_z + hv_z) + torch.clamp(head_sub_z, min=-2.0)
        return sub_z_t, coup_z_t, norm_z_t, head_anom_z

    @torch.no_grad()
    def score_layer(
        self,
        stats: LayerManifoldStats,
        k_pre: torch.Tensor,
        v: torch.Tensor,
        max_tokens: int = 128,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[float, float, float, torch.Tensor]:
        """Return `(subspace_z, kv_coupling_z, norm_z, head_anomaly_z[H_kv])` for one block at one layer."""
        sub_z_t, coup_z_t, norm_z_t, head_anom_z = self.score_layer_tensors(
            stats, k_pre, v, max_tokens=max_tokens, generator=generator
        )
        scalars = torch.stack([sub_z_t, coup_z_t, norm_z_t]).tolist()
        return float(scalars[0]), float(scalars[1]), float(scalars[2]), head_anom_z
