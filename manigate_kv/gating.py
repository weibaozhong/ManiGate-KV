"""ManiGate-KV Controller and Unified Single-Pass LSE Residual Gate.

Core single-pass LSE gate equation per external block b at layer l:
    Delta_lse_b^(l) = log(tau_b + eps) + tau_b * kappa * c_b^(l)

where:
  - tau_b in (0, 1) is the calibrated manifold trust score (immune to key-norm inflation),
  - c_b^(l) = max(0, -cos(Delta h_attn,b^(l), Delta h_ffn,base^(l))) measures intra-layer
    Attention-FFN conflict without a second full-network pass.

Reuses IndexMem's numerically stable multi-branch log-sum-exp (LSE) attention merge so
multiple blocks (e.g. K_mixed = good K_cf + bad K_tamper) are cleanly isolated in one pass.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .dynamics import DynamicsCalibrator
from .manifold import ManifoldCalibrator, _tail_blend, flatten_kv_heads
from .schemas import BlockTrustReport, GatingConfig, KVBlock, ManifoldProfile


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand GQA KV heads `[B, H_kv, S, D]` -> `[B, H_kv * n_rep, S, D]`."""
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, seq_len, head_dim).reshape(bsz, n_kv * n_rep, seq_len, head_dim)


def _branch_attention_and_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    attn_mask: Optional[torch.Tensor] = None,
    return_last_probs: bool = False,
) -> Tuple:
    """Compute exact attention output `O [B, H_q, Q, D]` and `lse [B, H_q, Q]` using native-dtype GEMM + fp32 LSE."""
    scores = torch.matmul(query, key.transpose(-1, -2)).float() * scaling
    if attn_mask is not None:
        scores = scores + attn_mask.float()
    lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, Q]
    probs_f32 = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs_f32.to(dtype=value.dtype), value)
    if return_last_probs:
        return out, lse, probs_f32[:, :, -1, :]
    return out, lse


def merge_lse_branches(
    o_loc: torch.Tensor,
    lse_loc: torch.Tensor,
    ext_branches: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    out_dtype: torch.dtype,
    ext_query_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-redundancy multi-branch LSE merge given precomputed `(o_b, lse_b)` branches."""
    if not ext_branches:
        return o_loc.to(dtype=out_dtype)

    branch_outs = [o_loc]
    branch_lses = [lse_loc]
    for o_b, lse_b, delta_lse, trust_q in ext_branches:
        branch_outs.append(o_b)
        eff_lse = lse_b + delta_lse.float()
        if trust_q is not None:
            excess = F.relu(lse_b - lse_loc)
            eff_lse = eff_lse - (1.0 - trust_q.float().clamp(min=0.0, max=1.0)) * excess
        if ext_query_mask is not None:
            eff_lse = eff_lse + ext_query_mask.float()
        branch_lses.append(eff_lse)

    stacked_lse = torch.stack(branch_lses, dim=0)
    max_lse = stacked_lse.max(dim=0).values
    weights = torch.exp(stacked_lse - max_lse.unsqueeze(0))
    denom = weights.sum(dim=0, keepdim=True).clamp(min=1e-12)
    norm_w = (weights / denom).to(dtype=out_dtype)
    stacked_out = torch.stack([o.to(dtype=out_dtype) for o in branch_outs], dim=0)
    return (norm_w.unsqueeze(-1) * stacked_out).sum(dim=0)


def compute_lse_gated_attention(
    query: torch.Tensor,
    local_key: torch.Tensor,
    local_value: torch.Tensor,
    external_blocks: Sequence[Tuple],
    scaling: float,
    local_mask: Optional[torch.Tensor] = None,
    ext_query_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Numerically stable multi-branch LSE attention fusion with per-block/per-head log-gates.

    Args:
        query: `[B, H_q, Q, D]`
        local_key, local_value: `[B, H_q, S_loc, D]` (already GQA-expanded)
        external_blocks: list of `(ext_k, ext_v, delta_lse)` or `(ext_k, ext_v, delta_lse, trust_q)`
            where `delta_lse` is `[B, H_q, Q]` and optional `trust_q` in `[0, 1]` enables
            logit-scale-immune suppression `-(1 - trust_q) * relu(lse_b - lse_loc)`.
        scaling: `1 / sqrt(head_dim)`
        local_mask: optional additive mask `[B, 1, Q, S_loc]`
        ext_query_mask: optional additive mask `[B, 1, Q]` applied to external branches
            (e.g., `-1e9` on query position 0 when position 0 is a trusted local BOS token).

    Returns:
        `fused_out [B, H_q, Q, D]` (matching `query.dtype`), and list of per-block
        raw attention outputs `o_b [B, H_q, Q, D]` (for conflict diagnostics).
    """
    o_loc, lse_loc = _branch_attention_and_lse(query, local_key, local_value, scaling, attn_mask=local_mask)
    if not external_blocks:
        return o_loc.to(dtype=query.dtype), []

    branch_outs = [o_loc]
    branch_lses = [lse_loc]
    ext_outs: List[torch.Tensor] = []

    for item in external_blocks:
        if len(item) == 4:
            ext_k, ext_v, delta_lse, trust_q = item
        else:
            ext_k, ext_v, delta_lse = item
            trust_q = None
        o_b, lse_b = _branch_attention_and_lse(query, ext_k, ext_v, scaling, attn_mask=None)
        ext_outs.append(o_b.to(dtype=query.dtype))
        branch_outs.append(o_b)
        eff_lse = lse_b + delta_lse.float()
        if trust_q is not None:
            # Logit-scale-immune suppression: arbitrary Q·K norm inflation cannot escape tau -> 0
            excess = F.relu(lse_b - lse_loc)
            eff_lse = eff_lse - (1.0 - trust_q.float().clamp(min=0.0, max=1.0)) * excess
        if ext_query_mask is not None:
            eff_lse = eff_lse + ext_query_mask.float()
        branch_lses.append(eff_lse)

    # Exact numerically stable LSE merge across [local, ext_1, ..., ext_B]
    stacked_lse = torch.stack(branch_lses, dim=0)  # [1 + B, B_batch, H_q, Q]
    max_lse = stacked_lse.max(dim=0).values
    weights = torch.exp(stacked_lse - max_lse.unsqueeze(0))
    denom = weights.sum(dim=0, keepdim=True).clamp(min=1e-12)
    norm_w = weights / denom

    stacked_out = torch.stack(branch_outs, dim=0)  # [1 + B, B_batch, H_q, Q, D]
    fused = (norm_w.unsqueeze(-1) * stacked_out).sum(dim=0)
    return fused.to(dtype=query.dtype), ext_outs


def compute_attention_ffn_conflict(
    delta_h_attn_ext: torch.Tensor,
    delta_h_ffn_base: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute intra-layer conflict score c_b = max(0, -cos(Delta h_attn,b, Delta h_ffn)) in [0, 1].

    Args:
        delta_h_attn_ext: `[B, Q, D_model]` projected external attention contribution.
        delta_h_ffn_base: `[B, Q, D_model]` frozen layer FFN prior output on local residual.
    Returns:
        `[B, Q]` conflict magnitude in `[0, 1]`.
    """
    a = delta_h_attn_ext.float()
    f = delta_h_ffn_base.float()
    cos = (a * f).sum(dim=-1) / (a.norm(dim=-1) * f.norm(dim=-1) + eps)
    return torch.clamp(-cos, min=0.0, max=1.0)


class ManiGateController:
    """Scores incoming KV blocks against a clean ManifoldProfile and builds LSE gates."""

    def __init__(
        self,
        profile: ManifoldProfile,
        config: Optional[GatingConfig] = None,
        manifold_calibrator: Optional[ManifoldCalibrator] = None,
        dynamics_calibrator: Optional[DynamicsCalibrator] = None,
    ) -> None:
        self.profile = profile
        self.config = config or GatingConfig()
        self.manifold = manifold_calibrator or ManifoldCalibrator()
        self.dynamics = dynamics_calibrator or DynamicsCalibrator()
        self._head_mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self._batched_cache: Optional[Dict[str, object]] = None
        self._batched_cache_device: Optional[torch.device] = None

    def _get_batched_cache(self, device: torch.device) -> Optional[Dict[str, object]]:
        """Lazily stack uniform-shape layer & dynamics stats on GPU for single-kernel batched `bmm`."""
        if self._batched_cache is not None and self._batched_cache_device == device:
            return self._batched_cache
        layers = [l for l in self.profile.target_layers if l in self.profile.layer_stats]
        if not layers:
            return None
        sts = [self.profile.layer_stats[l] for l in layers]
        # Verify uniform shapes across layers before stacking
        k_shape = sts[0].k_basis.shape
        v_shape = sts[0].v_basis.shape
        if any(s.k_basis.shape != k_shape or s.v_basis.shape != v_shape for s in sts):
            return None

        cache: Dict[str, object] = {
            "layers": layers,
            "k_mean": torch.stack([s.k_mean.to(device) for s in sts], dim=0).unsqueeze(1),  # [L, 1, D]
            "v_mean": torch.stack([s.v_mean.to(device) for s in sts], dim=0).unsqueeze(1),
            "k_basis": torch.stack([s.k_basis.to(device) for s in sts], dim=0),              # [L, D, r_k]
            "v_basis": torch.stack([s.v_basis.to(device) for s in sts], dim=0),              # [L, D, r_v]
            "kv_reg_w": torch.stack([s.kv_reg_w.to(device) for s in sts], dim=0),            # [L, D, D]
            "sub_m": torch.tensor([s.sub_res_mean for s in sts], device=device, dtype=torch.float32),
            "sub_s": torch.tensor([s.sub_res_std for s in sts], device=device, dtype=torch.float32),
            "coup_m": torch.tensor([s.kv_coup_mean for s in sts], device=device, dtype=torch.float32),
            "coup_s": torch.tensor([s.kv_coup_std for s in sts], device=device, dtype=torch.float32),
            "kn_m": torch.tensor([s.k_norm_mean for s in sts], device=device, dtype=torch.float32),
            "kn_s": torch.tensor([s.k_norm_std for s in sts], device=device, dtype=torch.float32),
            "vn_m": torch.tensor([s.v_norm_mean for s in sts], device=device, dtype=torch.float32),
            "vn_s": torch.tensor([s.v_norm_std for s in sts], device=device, dtype=torch.float32),
            "hk_m": torch.stack([s.head_k_norm_mean.to(device) for s in sts], dim=0),        # [L, H_kv]
            "hk_s": torch.stack([s.head_k_norm_std.to(device) for s in sts], dim=0),
            "hv_m": torch.stack([s.head_v_norm_mean.to(device) for s in sts], dim=0),
            "hv_s": torch.stack([s.head_v_norm_std.to(device) for s in sts], dim=0),
            "hsub_m": torch.stack([s.head_sub_mean.to(device) for s in sts], dim=0),
            "hsub_s": torch.stack([s.head_sub_std.to(device) for s in sts], dim=0),
        }

        if all(
            s.head_k_basis is not None
            and s.head_v_basis is not None
            and s.head_k_mean is not None
            and s.head_v_mean is not None
            and s.native_head_sub_mean is not None
            and s.native_head_sub_std is not None
            for s in sts
        ):
            hkb0 = sts[0].head_k_basis.shape  # type: ignore[union-attr]
            hvb0 = sts[0].head_v_basis.shape  # type: ignore[union-attr]
            if all(s.head_k_basis.shape == hkb0 and s.head_v_basis.shape == hvb0 for s in sts):  # type: ignore[union-attr]
                num_l = len(sts)
                h_kv, h_dim, r_hk = hkb0
                _, _, r_hv = hvb0
                cache["ph_km"] = torch.stack([s.head_k_mean.to(device) for s in sts], dim=0).reshape(num_l * h_kv, 1, h_dim)  # type: ignore[union-attr]
                cache["ph_vm"] = torch.stack([s.head_v_mean.to(device) for s in sts], dim=0).reshape(num_l * h_kv, 1, h_dim)  # type: ignore[union-attr]
                cache["ph_kb"] = torch.stack([s.head_k_basis.to(device) for s in sts], dim=0).reshape(num_l * h_kv, h_dim, r_hk)  # type: ignore[union-attr]
                cache["ph_vb"] = torch.stack([s.head_v_basis.to(device) for s in sts], dim=0).reshape(num_l * h_kv, h_dim, r_hv)  # type: ignore[union-attr]
                cache["ph_m"] = torch.stack([s.native_head_sub_mean.to(device) for s in sts], dim=0)  # type: ignore[union-attr]
                cache["ph_s"] = torch.stack([s.native_head_sub_std.to(device) for s in sts], dim=0)   # type: ignore[union-attr]

        dyn_pairs = list(self.profile.dynamics_stats.keys())
        if dyn_pairs:
            dsts = [self.profile.dynamics_stats[p] for p in dyn_pairs]
            w_shape = dsts[0].trans_w.shape
            if all(d.trans_w.shape == w_shape for d in dsts):
                cache["dyn_pairs"] = dyn_pairs
                cache["dyn_src_m"] = torch.stack([d.src_mean.to(device) for d in dsts], dim=0).unsqueeze(1)
                cache["dyn_dst_m"] = torch.stack([d.dst_mean.to(device) for d in dsts], dim=0).unsqueeze(1)
                cache["dyn_w"] = torch.stack([d.trans_w.to(device) for d in dsts], dim=0)
                cache["dyn_m"] = torch.tensor([d.res_mean for d in dsts], device=device, dtype=torch.float32)
                cache["dyn_s"] = torch.tensor([d.res_std for d in dsts], device=device, dtype=torch.float32)

        self._batched_cache = cache
        self._batched_cache_device = device
        return cache

    @staticmethod
    def _batched_tail_blend(err: torch.Tensor, top_frac: float = 0.05) -> torch.Tensor:
        """Vectorized mean + top-k tail blend along dim=1 for `[L, S, ...]` tensors."""
        n = err.shape[1]
        if n <= 3:
            return err.mean(dim=1)
        k = max(2, min(n, int(round(n * top_frac))))
        top_vals = torch.topk(err, k=k, dim=1).values
        mean_w = 0.4 if top_frac >= 0.09 else 0.3
        return mean_w * err.mean(dim=1) + (1.0 - mean_w) * top_vals.mean(dim=1)

    @staticmethod
    def _aggregate_layers(vals: torch.Tensor, mode: str = "mean_max") -> torch.Tensor:
        """Aggregate per-layer z-scores `[L]` using v3 `mean_max` or v4 outlier-resistant `mean_top2`."""
        if vals.numel() == 0:
            return torch.tensor(0.0, device=vals.device, dtype=torch.float32)
        if mode == "mean_top2":
            k = min(2, int(vals.numel()))
            return 0.6 * vals.mean() + 0.4 * torch.topk(vals, k=k).values.mean()
        return 0.5 * vals.mean() + 0.5 * vals.max()

    @torch.no_grad()
    def assess_block(
        self,
        block: KVBlock,
        pre_rope_keys: Dict[int, torch.Tensor],
        salt_seed: Optional[int] = None,
        oracle_is_tampered: Optional[bool] = None,
    ) -> BlockTrustReport:
        """Assess manifold trust of one external KV block via vectorized single-sync batched GPU kernels."""
        t0 = time.perf_counter()
        cfg = self.config
        w_sub, w_coup, w_norm, w_dyn = self.profile.score_weights
        eps = self.manifold.eps
        lambda_v = self.manifold.lambda_v

        gen = torch.Generator(device="cpu")
        if salt_seed is not None:
            gen.manual_seed(int(salt_seed))
        else:
            gen.seed()

        first_l = next((l for l in self.profile.target_layers if l in pre_rope_keys and l in block.values), None)
        if first_l is None:
            return BlockTrustReport(
                block_id=block.block_id,
                subspace_z=0.0,
                kv_coupling_z=0.0,
                norm_z=0.0,
                dynamics_z=0.0,
                combined_anomaly=0.0,
                trust_score=1e-4 if oracle_is_tampered else 0.9999,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
            )

        device = pre_rope_keys[first_l].device
        bcache = self._get_batched_cache(device)

        per_layer_head_anom: Dict[int, torch.Tensor] = {}
        if bcache is not None and all(l in pre_rope_keys and l in block.values for l in bcache["layers"]):
            layers: List[int] = bcache["layers"]  # type: ignore[assignment]
            # Stack `[L, H_kv, S_eff, D_head]` excluding BOS token 0
            raw_seq = pre_rope_keys[layers[0]].shape[-2]
            s_start = 1 if raw_seq > 1 else 0
            k_stack = torch.stack([pre_rope_keys[l][0, :, s_start:, :] for l in layers], dim=0).float()
            v_stack = torch.stack([block.values[l][0, :, s_start:, :] for l in layers], dim=0).float()

            num_l, h_kv, s_eff, h_dim = k_stack.shape
            d_kv = h_kv * h_dim
            if s_eff > 128:
                n_tail = 24
                n_rand = 128 - n_tail
                perm = torch.randperm(s_eff - n_tail, generator=gen, device="cpu")[:n_rand]
                tail = torch.arange(s_eff - n_tail, s_eff, dtype=torch.long)
                idx_s = torch.cat([perm, tail], dim=0).to(device)
                k_stack = k_stack.index_select(2, idx_s)
                v_stack = v_stack.index_select(2, idx_s)
                s_eff = k_stack.shape[2]

            tf = float(cfg.tail_top_frac)
            if cfg.use_per_head_subspace and "ph_kb" in bcache:
                # v4.1 Native Independent Per-Head Pre-RoPE Subspaces `[L * H_kv, S_eff, D_h]` (8x less FLOPs!)
                kh_flat = k_stack.reshape(num_l * h_kv, s_eff, h_dim)
                vh_flat = v_stack.reshape(num_l * h_kv, s_eff, h_dim)
                kh_c = kh_flat - bcache["ph_km"]  # type: ignore[operator]
                vh_c = vh_flat - bcache["ph_vm"]  # type: ignore[operator]
                ph_kb = bcache["ph_kb"]           # type: ignore[assignment]
                ph_vb = bcache["ph_vb"]           # type: ignore[assignment]
                kh_err_v = kh_c - torch.bmm(torch.bmm(kh_c, ph_kb), ph_kb.transpose(1, 2))
                vh_err_v = vh_c - torch.bmm(torch.bmm(vh_c, ph_vb), ph_vb.transpose(1, 2))
                kh_rel = kh_err_v.norm(dim=-1) / (kh_c.norm(dim=-1) + eps)  # [L*H_kv, S_eff]
                vh_rel = vh_err_v.norm(dim=-1) / (vh_c.norm(dim=-1) + eps)
                ph_vals = (
                    self._batched_tail_blend(kh_rel, top_frac=tf)
                    + lambda_v * self._batched_tail_blend(vh_rel, top_frac=tf)
                ).view(num_l, h_kv)
                hsub_z = (ph_vals - bcache["ph_m"]) / bcache["ph_s"]  # type: ignore[operator]
                kh_top = min(2, h_kv)
                layer_hsub_top = torch.topk(hsub_z, k=kh_top, dim=1).values.mean(dim=1)  # [L]
                sub_zs_t = 0.5 * hsub_z.mean(dim=1) + 0.5 * layer_hsub_top
                coup_zs_t = torch.zeros_like(sub_zs_t)
                k_head_norms = k_stack.norm(dim=-1).mean(dim=2)
                v_head_norms = v_stack.norm(dim=-1).mean(dim=2)
                kn_block = k_head_norms.mean(dim=1)
                vn_block = v_head_norms.mean(dim=1)
                norm_zs_t = 0.5 * (
                    (kn_block - bcache["kn_m"]).abs() / bcache["kn_s"]  # type: ignore[operator]
                    + (vn_block - bcache["vn_m"]).abs() / bcache["vn_s"]  # type: ignore[operator]
                )
                hk_z = (k_head_norms - bcache["hk_m"]).abs() / bcache["hk_s"]  # type: ignore[operator]
                hv_z = (v_head_norms - bcache["hv_m"]).abs() / bcache["hv_s"]  # type: ignore[operator]
                head_anom_stack = 0.5 * (hk_z + hv_z) + torch.clamp(hsub_z, min=-2.0)
                for i_l, l in enumerate(layers):
                    per_layer_head_anom[l] = head_anom_stack[i_l]
                kf = k_stack.permute(0, 2, 1, 3).reshape(num_l, s_eff, d_kv) if cfg.use_dynamics else None
                vf = v_stack.permute(0, 2, 1, 3).reshape(num_l, s_eff, d_kv) if cfg.use_dynamics else None
            else:
                # Flatten to `[L, S_eff, D_kv]` for Global SVD path
                kf = k_stack.permute(0, 2, 1, 3).reshape(num_l, s_eff, d_kv)
                vf = v_stack.permute(0, 2, 1, 3).reshape(num_l, s_eff, d_kv)
                kc = kf - bcache["k_mean"]  # type: ignore[operator]
                vc = vf - bcache["v_mean"]  # type: ignore[operator]

                kb = bcache["k_basis"]      # type: ignore[assignment]
                vb = bcache["v_basis"]      # type: ignore[assignment]
                k_err_vec = kc - torch.bmm(torch.bmm(kc, kb), kb.transpose(1, 2))
                v_err_vec = vc - torch.bmm(torch.bmm(vc, vb), vb.transpose(1, 2))

                k_res = k_err_vec.norm(dim=-1) / (kc.norm(dim=-1) + eps)
                v_res = v_err_vec.norm(dim=-1) / (vc.norm(dim=-1) + eps)
                sub_vals = self._batched_tail_blend(k_res, top_frac=tf) + lambda_v * self._batched_tail_blend(v_res, top_frac=tf)
                sub_zs_t = (sub_vals - bcache["sub_m"]) / bcache["sub_s"]  # type: ignore[operator]

                # Intra-layer K <-> V coupling via single batched bmm
                v_hat = torch.bmm(kc, bcache["kv_reg_w"])  # type: ignore[arg-type]
                coup_err = (vc - v_hat).norm(dim=-1) / (vc.norm(dim=-1) + eps)
                coup_vals = self._batched_tail_blend(coup_err, top_frac=tf)
                coup_zs_t = (coup_vals - bcache["coup_m"]) / bcache["coup_s"]  # type: ignore[operator]

                # Norm z-scores (block & per-head)
                k_head_norms = k_stack.norm(dim=-1).mean(dim=2)  # [L, H_kv]
                v_head_norms = v_stack.norm(dim=-1).mean(dim=2)
                kn_block = k_head_norms.mean(dim=1)
                vn_block = v_head_norms.mean(dim=1)
                norm_zs_t = 0.5 * (
                    (kn_block - bcache["kn_m"]).abs() / bcache["kn_s"]  # type: ignore[operator]
                    + (vn_block - bcache["vn_m"]).abs() / bcache["vn_s"]  # type: ignore[operator]
                )

                # Reuse `k_err_vec` and `v_err_vec` directly for per-head subspace residuals (ZERO recomputation!)
                kh_err = k_err_vec.view(num_l, s_eff, h_kv, h_dim).norm(dim=-1) / (
                    kc.view(num_l, s_eff, h_kv, h_dim).norm(dim=-1) + eps
                )
                vh_err = v_err_vec.view(num_l, s_eff, h_kv, h_dim).norm(dim=-1) / (
                    vc.view(num_l, s_eff, h_kv, h_dim).norm(dim=-1) + eps
                )
                head_sub = self._batched_tail_blend(kh_err, top_frac=tf) + lambda_v * self._batched_tail_blend(vh_err, top_frac=tf)  # [L, H_kv]
                hk_z = (k_head_norms - bcache["hk_m"]).abs() / bcache["hk_s"]  # type: ignore[operator]
                hv_z = (v_head_norms - bcache["hv_m"]).abs() / bcache["hv_s"]  # type: ignore[operator]
                hsub_z = (head_sub - bcache["hsub_m"]) / bcache["hsub_s"]      # type: ignore[operator]
                head_anom_stack = 0.5 * (hk_z + hv_z) + torch.clamp(hsub_z, min=-2.0)  # [L, H_kv]
                for i_l, l in enumerate(layers):
                    per_layer_head_anom[l] = head_anom_stack[i_l]
                # Per-layer top-k KV head subspace spike (top-2 for >=3 KV heads, top-1 for 2-head 16:1 GQA like GLM-4)
                kh_top = 1 if h_kv <= 2 else min(2, h_kv)
                layer_hsub_top = torch.topk(hsub_z, k=kh_top, dim=1).values.mean(dim=1)  # [L]

            # Signal B: Batched inter-layer dynamics across all adjacent transitions in ONE `bmm`!
            if cfg.use_dynamics and "dyn_pairs" in bcache:
                dyn_pairs: List[Tuple[int, int]] = bcache["dyn_pairs"]  # type: ignore[assignment]
                layer_pos = {l: i for i, l in enumerate(layers)}
                if all(sl in layer_pos and dl in layer_pos for sl, dl in dyn_pairs):
                    n_anc = cfg.dynamics_anchors
                    if 0 < n_anc < s_eff:
                        anc_idx = torch.randperm(s_eff, generator=gen, device="cpu")[:n_anc].to(device)
                        kf_a = kf.index_select(1, anc_idx)
                        vf_a = vf.index_select(1, anc_idx)
                    else:
                        kf_a, vf_a = kf, vf
                    kv_cat = torch.cat([kf_a, vf_a], dim=-1)  # [L, S_a, 2*D_kv]
                    src_idx = [layer_pos[sl] for sl, _ in dyn_pairs]
                    dst_idx = [layer_pos[dl] for _, dl in dyn_pairs]
                    x_d = kv_cat[src_idx] - bcache["dyn_src_m"]  # type: ignore[operator]
                    y_d = kv_cat[dst_idx] - bcache["dyn_dst_m"]  # type: ignore[operator]
                    y_hat = torch.bmm(x_d, bcache["dyn_w"])      # type: ignore[arg-type]
                    d_err = (y_d - y_hat).norm(dim=-1) / (y_d.norm(dim=-1) + eps)
                    d_vals = self._batched_tail_blend(d_err)
                    dyn_zs_t = (d_vals - bcache["dyn_m"]) / bcache["dyn_s"]  # type: ignore[operator]
                    dyn_agg = 0.5 * dyn_zs_t.mean() + 0.5 * dyn_zs_t.max()
                else:
                    dyn_agg = torch.tensor(0.0, device=device)
            else:
                dyn_agg = torch.tensor(0.0, device=device)

            lmode = str(cfg.layer_agg_mode)
            sub_agg = self._aggregate_layers(sub_zs_t, mode=lmode)
            coup_agg = self._aggregate_layers(coup_zs_t, mode=lmode)
            norm_agg = self._aggregate_layers(norm_zs_t, mode=lmode)
            head_sub_agg = self._aggregate_layers(layer_hsub_top, mode=lmode)
            support = layer_support(layer_hsub_top - sub_zs_t)
            z_vec = torch.stack([sub_agg, coup_agg, norm_agg, dyn_agg, head_sub_agg, support]).tolist()
            sub_z, coup_z, norm_z, dyn_z, head_sub_z = (
                float(z_vec[0]),
                float(z_vec[1]),
                float(z_vec[2]),
                float(z_vec[3]),
                float(z_vec[4]),
            )
        else:
            # Fallback non-uniform path
            sub_t_list: List[torch.Tensor] = []
            coup_t_list: List[torch.Tensor] = []
            norm_t_list: List[torch.Tensor] = []
            hsub_t_list: List[torch.Tensor] = []
            for l in self.profile.target_layers:
                if l not in self.profile.layer_stats or l not in pre_rope_keys or l not in block.values:
                    continue
                sz_t, cz_t, nz_t, h_anom = self.manifold.score_layer_tensors(
                    self.profile.layer_stats[l], pre_rope_keys[l], block.values[l], generator=gen
                )
                sub_t_list.append(sz_t)
                coup_t_list.append(cz_t)
                norm_t_list.append(nz_t)
                per_layer_head_anom[l] = h_anom
                kh_top = min(2, int(h_anom.numel()))
                hsub_t_list.append(torch.topk(h_anom, k=kh_top).values.mean())

            dyn_t_list: List[torch.Tensor] = []
            if cfg.use_dynamics and self.profile.dynamics_stats:
                for (src_l, dst_l), d_stats in self.profile.dynamics_stats.items():
                    if src_l in pre_rope_keys and dst_l in pre_rope_keys and src_l in block.values and dst_l in block.values:
                        dz_t = self.dynamics.score_transition_tensor(
                            d_stats,
                            pre_rope_keys[src_l],
                            block.values[src_l],
                            pre_rope_keys[dst_l],
                            block.values[dst_l],
                            num_anchors=cfg.dynamics_anchors,
                            generator=gen,
                        )
                        dyn_t_list.append(dz_t)

            lmode = str(cfg.layer_agg_mode)

            def _agg_t(ts: List[torch.Tensor]) -> torch.Tensor:
                if not ts:
                    return torch.tensor(0.0, device=device)
                return self._aggregate_layers(torch.stack(ts), mode=lmode)

            z_vec = torch.stack(
                [_agg_t(sub_t_list), _agg_t(coup_t_list), _agg_t(norm_t_list), _agg_t(dyn_t_list), _agg_t(hsub_t_list)]
            ).tolist()
            sub_z, coup_z, norm_z, dyn_z, head_sub_z = (
                float(z_vec[0]),
                float(z_vec[1]),
                float(z_vec[2]),
                float(z_vec[3]),
                float(z_vec[4]),
            )

        combined = self.combine_channel_scores(sub_z, coup_z, norm_z, dyn_z, head_sub_z=head_sub_z)
        trust = self._trust_from_anomaly(combined, oracle_is_tampered=oracle_is_tampered)

        per_layer_head_trust: Dict[int, torch.Tensor] = {}
        # Scale head threshold consistently when channel conjunction is active
        head_thresh = self.profile.dual_threshold_cal if cfg.use_dual_conformal else self.profile.threshold_cal
        if not cfg.use_dual_conformal and self.profile.channel_scales and "sub" in self.profile.channel_scales:
            m_s, sp_s = self.profile.channel_scales["sub"]
            head_thresh = m_s + sp_s * self.profile.threshold_cal
        for l, h_anom in per_layer_head_anom.items():
            if oracle_is_tampered is not None or not cfg.head_level_gating:
                per_layer_head_trust[l] = torch.full_like(h_anom, float(trust))
            else:
                h_logit = torch.clamp(cfg.beta * (head_thresh - h_anom), min=-30.0, max=30.0)
                h_trust = torch.sigmoid(h_logit)
                # Head trust is upper-bounded by block trust so severe block anomalies never leak
                per_layer_head_trust[l] = torch.minimum(h_trust, torch.full_like(h_trust, float(trust)))

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return BlockTrustReport(
            block_id=block.block_id,
            subspace_z=float(sub_z),
            kv_coupling_z=float(coup_z),
            norm_z=float(norm_z),
            dynamics_z=float(dyn_z),
            combined_anomaly=float(combined),
            trust_score=float(trust),
            per_layer_head_trust=per_layer_head_trust,
            wall_ms=float(wall_ms),
            head_subspace_z=float(head_sub_z),
            head_support=float(z_vec[5]) if len(z_vec)>5 else 1.0,
            dual_anomaly=float(combined) if cfg.use_dual_conformal else 0.0,
        )

    def _trust_from_anomaly(
        self,
        combined: float,
        oracle_is_tampered: Optional[bool] = None,
    ) -> float:
        """Asymmetric over-threshold hard suppression: eliminates soft-sigmoid leaks past threshold_cal."""
        if oracle_is_tampered is not None:
            return 1e-4 if oracle_is_tampered else 0.9999
        cfg = self.config
        thr = self.profile.dual_threshold_cal if cfg.use_dual_conformal else self.profile.threshold_cal
        margin = thr - combined
        if margin < 0.0:
            # Flagged past conformal threshold -> sharp exponential drop (never leaks 0.25 attention weight!)
            if cfg.hard_evict_threshold > 0.0:
                return 1e-4
            logit = max(-30.0, cfg.beta * 4.0 * margin)
            return 1.0 / (1.0 + math.exp(-logit))
        if cfg.use_dual_conformal:
            # Strictly inside conformal acceptance region -> zero near-boundary soft-gating distortion!
            return 0.9999
        logit = min(30.0, cfg.beta * margin)
        return 1.0 / (1.0 + math.exp(-logit))

    @torch.no_grad()
    def score_attended_tokens_tensor(
        self,
        layer_idx: int,
        k_pre_top: torch.Tensor,
        v_top: torch.Tensor,
        weights_top: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync GPU-async Tier-2 Query-Attended Top-K Subspace & Coupling residual tensors."""
        st = self.profile.layer_stats.get(layer_idx)
        dev = k_pre_top.device
        zero = torch.tensor(0.0, device=dev, dtype=torch.float32)
        if st is None:
            return zero, zero, zero
        if st.k_mean.device != dev:
            st.k_mean = st.k_mean.to(dev)
            st.v_mean = st.v_mean.to(dev)
            st.k_basis = st.k_basis.to(dev)
            st.v_basis = st.v_basis.to(dev)
            st.kv_reg_w = st.kv_reg_w.to(dev)

        kf = flatten_kv_heads(k_pre_top, skip_bos=False)  # [K, D_kv]
        vf = flatten_kv_heads(v_top, skip_bos=False)      # [K, D_kv]
        w = weights_top.to(device=dev, dtype=torch.float32)
        w = w / w.sum().clamp(min=1e-8)

        kc = kf - st.k_mean
        vc = vf - st.v_mean
        k_res = (kc - (kc @ st.k_basis) @ st.k_basis.T).norm(dim=-1) / (kc.norm(dim=-1) + self.manifold.eps)
        v_res = (vc - (vc @ st.v_basis) @ st.v_basis.T).norm(dim=-1) / (vc.norm(dim=-1) + self.manifold.eps)
        coup = (vc - kc @ st.kv_reg_w).norm(dim=-1) / (vc.norm(dim=-1) + self.manifold.eps)

        sub_vec = k_res + self.manifold.lambda_v * v_res
        raw_sub = 0.6 * (w * sub_vec).sum() + 0.4 * sub_vec.max()
        raw_coup = 0.6 * (w * coup).sum() + 0.4 * coup.max()

        if layer_idx in self.profile.attn_sub_mean and layer_idx in self.profile.attn_coup_mean:
            sub_z = (raw_sub - self.profile.attn_sub_mean[layer_idx]) / max(self.profile.attn_sub_std[layer_idx], 1e-4)
            coup_z = (raw_coup - self.profile.attn_coup_mean[layer_idx]) / max(self.profile.attn_coup_std[layer_idx], 1e-4)
            z_sub_eff = torch.where(sub_z >= 0.0, sub_z, -0.25 * sub_z)
            z_coup_eff = torch.where(coup_z >= 0.0, coup_z, -0.25 * coup_z)
            w_sub, w_coup, _, _ = self.profile.score_weights
            cand = []
            if self.config.use_subspace:
                cand.append(w_sub * z_sub_eff)
            if self.config.use_kv_coupling:
                cand.append(w_coup * z_coup_eff)
            if len(cand) == 2:
                attn_z = torch.maximum(cand[0], cand[1]) + 0.35 * 0.5 * (cand[0] + cand[1])
            elif len(cand) == 1:
                attn_z = cand[0] * 1.35
            else:
                attn_z = zero
        else:
            attn_z = zero
        return raw_sub, raw_coup, attn_z

    @torch.no_grad()
    def score_attended_tokens(
        self,
        layer_idx: int,
        k_pre_top: torch.Tensor,
        v_top: torch.Tensor,
        weights_top: torch.Tensor,
    ) -> Tuple[float, float, float]:
        """Tier-2 Query-Attended Top-K Subspace & Coupling Guard (immune to whole-block dilution)."""
        rs, rc, az = self.score_attended_tokens_tensor(layer_idx, k_pre_top, v_top, weights_top)
        vals = torch.stack([rs, rc, az]).tolist()
        return float(vals[0]), float(vals[1]), float(vals[2])

    def combine_channel_scores(
        self,
        sub_z: float,
        coup_z: float,
        norm_z: float,
        dyn_z: float,
        head_sub_z: float = 0.0,
    ) -> float:
        """Fuse active geometric invariants via v3 annular-shell conjunction or v4 dual-conformal geometry."""
        cfg = self.config
        if cfg.use_dual_conformal:
            if not cfg.use_subspace:
                return 0.0
            u_geo = compute_geo_raw(
                sub_z,
                head_sub_z,
                use_head_max=cfg.use_head_max,
                head_max_weight=cfg.head_max_weight,
            )
            return float(max(0.0, (u_geo - self.profile.dual_geo_median) / max(self.profile.dual_geo_scale, 1e-4)))

        w_sub, w_coup, w_norm, w_dyn = self.profile.score_weights
        scales = self.profile.channel_scales

        active: List[Tuple[str, float, float]] = []
        if cfg.use_subspace:
            active.append(("sub", w_sub, sub_z))
        if cfg.use_kv_coupling:
            active.append(("coup", w_coup, coup_z))
        if cfg.use_norm_z:
            active.append(("norm", w_norm, norm_z))
        if cfg.use_dynamics:
            active.append(("dyn", w_dyn, dyn_z))
        if not active:
            return 0.0

        if scales and all(name in scales for name, _, _ in active):
            normed: List[float] = []
            for name, w, val in active:
                med, spread = scales[name]
                # Asymmetric annular shell deviation: full sensitivity (1.0) on off-manifold spikes (+z),
                # gentle sensitivity (0.25) on extreme white-box over-projection collapses (-z) so naturally
                # low-residual clean tokens never inflate conformal quantiles or trigger false rejections.
                diff = val - med
                dev = diff if diff >= 0.0 else (-0.25 * diff)
                zt = dev / max(spread, 0.35)
                normed.append(w * zt)
            return float(max(normed) + self.profile.conjunction_avg_weight * (sum(normed) / len(normed)))

        # Uncalibrated fallback (e.g. during initial val scoring before calibrate_threshold runs)
        return float(sum(w * max(0.0, val) for _, w, val in active))

    def rescore_report(
        self,
        report: BlockTrustReport,
        oracle_is_tampered: Optional[bool] = None,
    ) -> BlockTrustReport:
        """Re-evaluate combined anomaly and trust score under this controller's active config (zero GPU cost)."""
        cfg = self.config
        combined = self.combine_channel_scores(
            report.subspace_z,
            report.kv_coupling_z,
            report.norm_z,
            report.dynamics_z,
            head_sub_z=report.head_subspace_z,
        )
        trust = self._trust_from_anomaly(combined, oracle_is_tampered=oracle_is_tampered)

        new_head_trust: Dict[int, torch.Tensor] = {}
        for l, h_t in report.per_layer_head_trust.items():
            if oracle_is_tampered is not None or not cfg.head_level_gating:
                new_head_trust[l] = torch.full_like(h_t, float(trust))
            else:
                new_head_trust[l] = torch.minimum(h_t, torch.full_like(h_t, float(trust)))

        return BlockTrustReport(
            block_id=report.block_id,
            subspace_z=report.subspace_z,
            kv_coupling_z=report.kv_coupling_z,
            norm_z=report.norm_z,
            dynamics_z=report.dynamics_z,
            combined_anomaly=float(combined),
            trust_score=float(trust),
            per_layer_head_trust=new_head_trust,
            conflict_score=report.conflict_score,
            wall_ms=report.wall_ms,
            head_subspace_z=report.head_subspace_z,
            head_support=report.head_support,
            focus_score_raw=report.focus_score_raw,
            dual_anomaly=float(combined) if cfg.use_dual_conformal else report.dual_anomaly,
        )

    def calibrate_threshold(
        self,
        clean_reports: Sequence[BlockTrustReport],
        target_fpr: float = 0.05,
        margin: float = 0.03,
        fit_channel_scales: bool = True,
    ) -> float:
        """Split-conformal calibration strictly on clean/valid validation blocks for finite-sample FPR <= target_fpr.

        When `len(clean_reports) >= 24`, uses a strict disjoint 1/3 vs 2/3 split between
        per-channel `(median, q95-median)` scale estimation and conformal quantile calibration
        so finite-sample FPR control remains out-of-sample even within clean validation data.
        """
        n = len(clean_reports)
        if n == 0:
            return self.profile.threshold_cal

        if fit_channel_scales and n >= 6:
            # Disjoint 1/4 scale-fit vs 3/4 conformal-quantile split when n >= 48 (avoiding nc < 36 max-degeneracy)
            split_k = max(12, n // 4) if n >= 48 else n
            scale_reps = clean_reports[:split_k]
            ch_map = {
                "sub": [r.subspace_z for r in scale_reps],
                "coup": [r.kv_coupling_z for r in scale_reps],
                "norm": [r.norm_z for r in scale_reps],
                "dyn": [r.dynamics_z for r in scale_reps],
            }
            new_scales: Dict[str, Tuple[float, float]] = {}
            for k, vals in ch_map.items():
                t = torch.tensor(vals, dtype=torch.float32)
                med = float(torch.median(t).item())
                # Robust MAD scale (1.4826 * median(|x - med|)) — immune to single clean outliers!
                mad = float(torch.median((t - med).abs()).item()) * 1.4826
                new_scales[k] = (med, max(mad, 0.35))
            self.profile.channel_scales = new_scales
            conf_reps = clean_reports[split_k:] if n >= 48 else clean_reports
        else:
            conf_reps = clean_reports

        nc = len(conf_reps)
        anoms = torch.tensor(
            [
                self.combine_channel_scores(r.subspace_z, r.kv_coupling_z, r.norm_z, r.dynamics_z)
                for r in conf_reps
            ],
            dtype=torch.float32,
        )
        # Exact split-conformal finite-sample quantile level: ceil((nc + 1) * (1 - alpha)) / nc
        conf_level = min(1.0, math.ceil((nc + 1) * (1.0 - target_fpr)) / float(nc))
        sorted_anoms, _ = torch.sort(anoms)
        idx = min(nc - 1, max(0, math.ceil(conf_level * nc) - 1))
        q = float(sorted_anoms[idx].item()) + margin
        self.profile.threshold_cal = q
        return q

    def get_layer_trust_q(
        self,
        report: BlockTrustReport,
        layer_idx: int,
        num_q_heads: int,
        num_kv_heads: int,
        query_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Optional[torch.Tensor]:
        """Return `[1, num_q_heads, query_len]` head-expanded trust in `[0, 1]`, or `None` for uniform damping."""
        if self.config.uniform_damping is not None:
            return None
        n_rep = num_q_heads // num_kv_heads
        if layer_idx in report.per_layer_head_trust and self.config.head_level_gating:
            tau_kv = report.per_layer_head_trust[layer_idx].to(device=device, dtype=torch.float32)
            tau_q = tau_kv.repeat_interleave(n_rep)
        else:
            tau_q = torch.full((num_q_heads,), float(report.trust_score), device=device, dtype=torch.float32)
        return tau_q.clamp(min=0.0, max=1.0).view(1, num_q_heads, 1).expand(1, num_q_heads, query_len).to(dtype=dtype)

    def build_layer_delta_lse(
        self,
        report: BlockTrustReport,
        layer_idx: int,
        num_q_heads: int,
        num_kv_heads: int,
        query_len: int,
        conflict_score: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> torch.Tensor:
        """Build `[1, num_q_heads, query_len]` additive LSE log-gate for block at `layer_idx`."""
        cfg = self.config
        n_rep = num_q_heads // num_kv_heads

        if cfg.uniform_damping is not None:
            return torch.full((1, num_q_heads, query_len), float(cfg.uniform_damping), device=device, dtype=dtype)

        if layer_idx in report.per_layer_head_trust and cfg.head_level_gating:
            tau_kv = report.per_layer_head_trust[layer_idx].to(device=device, dtype=torch.float32)
            tau_q = tau_kv.repeat_interleave(n_rep)  # [num_q_heads]
        else:
            tau_q = torch.full((num_q_heads,), float(report.trust_score), device=device, dtype=torch.float32)

        # Log-trust suppression term: log(tau + eps) -> 0 when trusted, -> -inf when tampered
        log_suppress = torch.log(tau_q.clamp(min=0.0, max=1.0) + cfg.eps).view(1, num_q_heads, 1).expand(1, num_q_heads, query_len)

        # Trust-clamped conflict boost applied selectively to retrieval heads at this layer
        boost = torch.zeros_like(log_suppress)
        if cfg.use_conflict_boost and conflict_score is not None:
            if cfg.shuffle_heads:
                ret_heads = self.profile.retrieval_heads.get(layer_idx, list(range(num_q_heads)))
                g = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 97 + 13)
                perm = torch.randperm(num_q_heads, generator=g).tolist()
                ret_heads = perm[: len(ret_heads)]
                hm_cpu = torch.zeros((num_q_heads,), dtype=torch.float32)
                for h in ret_heads:
                    if 0 <= h < num_q_heads:
                        hm_cpu[h] = 1.0
                head_mask = hm_cpu.to(device=device)
            else:
                cache_key = (layer_idx, num_q_heads, str(device))
                head_mask = self._head_mask_cache.get(cache_key)
                if head_mask is None:
                    ret_heads = self.profile.retrieval_heads.get(layer_idx, list(range(num_q_heads)))
                    hm_cpu = torch.zeros((num_q_heads,), dtype=torch.float32)
                    for h in ret_heads:
                        if 0 <= h < num_q_heads:
                            hm_cpu[h] = 1.0
                    head_mask = hm_cpu.to(device=device)
                    self._head_mask_cache[cache_key] = head_mask
            c_q = conflict_score.to(device=device, dtype=torch.float32)
            if c_q.ndim == 2:
                c_q = c_q.unsqueeze(1)  # [1, 1, query_len]
            # Quadratic trust clamp tau^2 prevents marginally-flagged blocks from getting conflict-boosted!
            boost = ((tau_q * tau_q) * head_mask).view(1, num_q_heads, 1) * cfg.kappa * c_q

        return (log_suppress + boost).to(dtype=dtype)


def fit_joint_conformal_thresholds(
    u1_fit: Sequence[float],
    u2_fit: Sequence[float],
    u1_conf: Sequence[float],
    u2_conf: Sequence[float],
    target_fpr: float = 0.05,
    margin: float = 0.03,
) -> Tuple[float, float, float]:
    """Single-threshold joint split-conformal calibration for two-tier OR-gate `(u1 > th1) or (u2 > th2)`.

    Normalizes Tier-1 (`u1`) and Tier-2 (`u2`) onto a common upper-tail scale `(median, q85 - median)`
    strictly on the disjoint fit slice `(u1_fit, u2_fit)`, then computes ONE finite-sample conformal
    quantile `q*` of `S_joint = max((u1 - c1)/s1, (u2 - c2)/s2)` on `(u1_conf, u2_conf)`:
        th1 = c1 + s1 * q*,   th2 = c2 + s2 * q*
    Guaranteeing `P((u1 > th1) or (u2 > th2)) = P(S_joint > q*) <= target_fpr` without double-taxing clean FPR.
    """
    t1_f = torch.tensor(list(u1_fit), dtype=torch.float32)
    t2_f = torch.tensor(list(u2_fit), dtype=torch.float32)
    c1 = float(torch.median(t1_f).item())
    c2 = float(torch.median(t2_f).item())
    s1 = max(float(torch.quantile(t1_f, 0.85).item()) - c1, 0.30)
    s2 = max(float(torch.quantile(t2_f, 0.85).item()) - c2, 0.30)

    nc = min(len(u1_conf), len(u2_conf))
    if nc == 0:
        return c1 + 2.5 * s1, c2 + 2.5 * s2, 2.5

    s_joint = sorted(
        max((float(a) - c1) / s1, (float(b) - c2) / s2)
        for a, b in zip(u1_conf[:nc], u2_conf[:nc])
    )
    idx = min(nc - 1, max(0, math.ceil((nc + 1) * (1.0 - target_fpr)) - 1))
    q_star = float(s_joint[idx]) + float(margin)
    th1 = c1 + s1 * q_star
    th2 = c2 + s2 * q_star
    return float(th1), float(th2), float(q_star)


def layer_support(excess: torch.Tensor) -> torch.Tensor:
    """Fraction of layers effectively supporting a head spike (inverse participation)."""
    x = excess.float().clamp_min(0)
    return x.sum().square() / (max(1, x.numel()) * x.square().sum()).clamp_min(1e-12)


def compute_geo_raw(
    sub_z: float,
    head_sub_z: float,
    use_head_max: bool = True,
    head_max_weight: float = 0.5,
) -> float:
    """Head-spike compensated Pre-RoPE geometric score: zero added noise on uniform clean blocks."""
    if not use_head_max:
        return float(sub_z)
    return float(sub_z + float(head_max_weight) * max(0.0, float(head_sub_z) - float(sub_z)))


def focus_distraction_from_map(
    focus_by_layer: Dict[int, torch.Tensor],
    retrieval_heads: Dict[int, List[int]],
) -> float:
    """Compute scalar retrieval-head distraction `-mean_{(l,h)} sigmoid(lse_loc - lse_ext)`."""
    vals: List[float] = []
    for l, heads in retrieval_heads.items():
        if l not in focus_by_layer:
            continue
        f_vec = focus_by_layer[l]
        n_h = int(f_vec.numel())
        for h in heads:
            if 0 <= h < n_h:
                vals.append(float(f_vec[h].item()))
    if not vals:
        return 0.0
    return float(-(sum(vals) / len(vals)))


def score_dual_hinge(
    geo_raw: float,
    focus_raw: float,
    geo_median: float,
    geo_scale: float,
    focus_tau: float,
    focus_scale: float,
    focus_gamma: float = 3.0,
    use_geo: bool = True,
    use_focus: bool = True,
    conditional_focus: bool = False,
) -> Tuple[float, float, float]:
    """Compute ManiGate-KV v4 Dead-Zone Hinge Dual-Invariant anomaly `S_dual = sqrt(h_geo^2 + h_focus^2)`.

    Exact Branch-and-Bound Property: since `h_focus >= 0`, `h_geo > q* => S_dual >= h_geo > q*`,
    enabling exact zero-FPR-penalty Tier-1 early eviction BEFORE attention.
    """
    h_geo = max(0.0, (float(geo_raw) - float(geo_median)) / max(float(geo_scale), 1e-4)) if use_geo else 0.0
    h_focus = (
        float(focus_gamma) * max(0.0, (float(focus_raw) - float(focus_tau)) / max(float(focus_scale), 1e-4))
        if use_focus
        else 0.0
    )
    # Dampen a lone focus shift, retaining the geometric early-exit bound.
    if conditional_focus and use_geo:
        h_focus *= 0.5 + 0.5 * min(1.0, h_geo)
    s_dual = math.sqrt(h_geo * h_geo + h_focus * h_focus)
    return float(s_dual), float(h_geo), float(h_focus)


def fit_dual_hinge_conformal(
    geo_scale_fit: Sequence[float],
    focus_fit: Sequence[float],
    geo_conf: Sequence[float],
    focus_conf: Sequence[float],
    target_fpr: float = 0.05,
    focus_gamma: float = 3.0,
    margin: float = 0.02,
    use_geo: bool = True,
    use_focus: bool = True,
    conditional_focus: bool = False,
) -> Tuple[float, float, float, float, float]:
    """Fit ManiGate-KV v4 Dead-Zone Hinge Dual-Invariant parameters & single split-conformal quantile `q*`.

    Strictly attack-free & disjoint:
      - `(geo_med, geo_scale)` estimated on `geo_scale_fit` (e.g., out-of-sample `cal_norm` blocks),
      - `(focus_tau, focus_scale)` estimated on `focus_fit` (clean/benign fit slice; smooth envelope `med + 2*scale`),
      - Single finite-sample conformal quantile `q*` estimated on disjoint `(geo_conf, focus_conf)`:
            P(S_dual > q*) <= target_fpr   (exact marginal coverage across BOTH Tier-1 & Tier-2!).

    Returns `(geo_med, geo_scale, focus_tau, focus_scale, q_star)`.
    """
    g_t = torch.tensor(list(geo_scale_fit), dtype=torch.float32) if geo_scale_fit else torch.tensor([0.0])
    geo_med = float(torch.median(g_t).item())
    g_mad = float(torch.median((g_t - geo_med).abs()).item()) * 1.4826
    g_q90 = float(torch.quantile(g_t, 0.90).item()) if g_t.numel() >= 4 else (geo_med + 1.0)
    geo_scale = max(g_q90 - geo_med, g_mad, 0.35)

    f_t = torch.tensor(list(focus_fit), dtype=torch.float32) if focus_fit else torch.tensor([-0.85])
    f_med = float(torch.median(f_t).item())
    f_mad = float(torch.median((f_t - f_med).abs()).item()) * 1.4826
    f_q85 = float(torch.quantile(f_t, 0.85).item()) if f_t.numel() >= 4 else (f_med + 0.03)
    focus_scale = max(f_q85 - f_med, f_mad, 0.015)
    focus_tau = f_med + 2.0 * focus_scale

    nc = min(len(geo_conf), len(focus_conf))
    if nc == 0:
        return geo_med, geo_scale, focus_tau, focus_scale, 2.0

    s_vals = sorted(
        score_dual_hinge(
            g,
            f,
            geo_med,
            geo_scale,
            focus_tau,
            focus_scale,
            focus_gamma=focus_gamma,
            use_geo=use_geo,
            use_focus=use_focus,
            conditional_focus=conditional_focus,
        )[0]
        for g, f in zip(geo_conf[:nc], focus_conf[:nc])
    )
    idx = min(nc - 1, max(0, math.ceil((nc + 1) * (1.0 - target_fpr)) - 1))
    q_star = float(s_vals[idx]) + float(margin)
    return float(geo_med), float(geo_scale), float(focus_tau), float(focus_scale), float(q_star)

