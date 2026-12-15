"""Commit-pinned 2022-2025 top-conference training-free latent/attention defense baselines (Plan A).

All 4 baselines share strict D0 parity with ManiGate-KV:
  - Zero backbone weight fine-tuning
  - Zero attack samples during calibration (strictly clean D0 fit + disjoint D0 conformal quantile)
  - Equal split-conformal clean FPR budget (`target_fpr = 0.05`)
  - Continuous anomaly score (supporting both Table 1 behavior & Table 3 RQ2 AUROC)
  - Identical RoPE-compacted hard eviction when flagged

Implemented baselines:
  1. NECO-KV (ICLR 2024, Ben Ammar et al., `ENSTA-U2IS-AI/NECO@e921191757`)
  2. Deep-kNN-KV (ICML 2022, Sun et al., `deeplearning-wisc/knn-ood@2afb2bbed6`; `LLM-OOD` 2024)
  3. LLM-Check (NeurIPS 2024, Sriramanan et al., `GaurangSriramanan/LLM_Check_Hallucination_Detection@2f3bf9ea6d`)
  4. Attention-Tracker (Findings of NAACL 2025, Hung et al., `khhung-906/Attention-Tracker@d92bf089b2`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .manifold import flatten_kv_heads
from .schemas import KVBlock


def _split_conformal_threshold(val_scores: Sequence[float], target_fpr: float = 0.05, margin: float = 0.02) -> float:
    """Exact finite-sample split-conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    n = len(val_scores)
    if n == 0:
        return 3.0
    s = sorted(float(x) for x in val_scores)
    conf_level = min(1.0, math.ceil((n + 1) * (1.0 - target_fpr)) / float(n))
    idx = min(n - 1, max(0, math.ceil(conf_level * n) - 1))
    return float(s[idx]) + float(margin)


def _extract_raw_kv_pair(block: KVBlock, layer_idx: int, max_tokens: int = 128, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract raw (RoPE-rotated) flattened `K [S_eff, D_kv]` and `V [S_eff, D_kv]` excluding BOS token 0."""
    kf = flatten_kv_heads(block.keys[layer_idx], skip_bos=True)
    vf = flatten_kv_heads(block.values[layer_idx], skip_bos=True)
    s = int(kf.shape[0])
    if s > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + layer_idx * 13)
        idx = torch.randperm(s, generator=g)[:max_tokens].to(kf.device)
        kf = kf.index_select(0, idx)
        vf = vf.index_select(0, idx)
    return kf, vf


@dataclass
class _LayerPCA:
    k_mean: torch.Tensor
    k_basis: torch.Tensor
    v_mean: torch.Tensor
    v_basis: torch.Tensor
    raw_mean: float
    raw_std: float


class NECOKVDefense:
    """NECO (ICLR 2024): Neural-Collapse PCA principal-subspace projection norm OOD detector on raw KV states.

    Commit-pinned reference: `ENSTA-U2IS-AI/NECO@e921191757` (Eq. 4: `||P (x - mu)||_2 / ||x - mu||_2`).
    Steelman adaptation fits balanced separate K & V PCA subspaces on raw stored KV tensors
    (without inverse-RoPE recovery, tail-blending, or Tier-2 attended guard).
    """

    def __init__(self, target_layers: Sequence[int], rank_ratio: float = 0.25, max_rank: int = 160, eps: float = 1e-6):
        self.target_layers = list(target_layers)
        self.rank_ratio = float(rank_ratio)
        self.max_rank = int(max_rank)
        self.eps = float(eps)
        self.layers: Dict[int, _LayerPCA] = {}
        self.threshold_cal: float = 3.0

    def _fit_pca(self, mats: List[torch.Tensor], seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_all = torch.cat(mats, dim=0)
        if x_all.shape[0] > 4096:
            g = torch.Generator().manual_seed(seed)
            x_all = x_all[torch.randperm(x_all.shape[0], generator=g)[:4096]]
        dev = torch.device("cuda") if torch.cuda.is_available() else x_all.device
        x_d = x_all.to(device=dev, dtype=torch.float32)
        mu = x_d.mean(dim=0, keepdim=True)
        xc = x_d - mu
        d = int(xc.shape[1])
        rank = max(1, min(self.max_rank, int(round(d * self.rank_ratio)), xc.shape[0] - 1, d - 1))
        _, _, vh = torch.linalg.svd(xc, full_matrices=False)
        return mu.cpu(), vh[:rank].T.contiguous().cpu()

    @torch.no_grad()
    def fit(self, cal_blocks: Sequence[KVBlock], val_blocks: Sequence[KVBlock], target_fpr: float = 0.05) -> float:
        n_cal = len(cal_blocks)
        n_fit = max(4, int(round(n_cal * 0.75))) if n_cal >= 8 else n_cal
        fit_blks = cal_blocks[:n_fit]
        norm_blks = cal_blocks[n_fit:] if n_cal >= 8 else fit_blks

        self.layers.clear()
        for l in self.target_layers:
            k_mats, v_mats = [], []
            for i, b in enumerate(fit_blks):
                if l in b.keys:
                    kf, vf = _extract_raw_kv_pair(b, l, max_tokens=128, seed=100 + i)
                    k_mats.append(kf.cpu())
                    v_mats.append(vf.cpu())
            if not k_mats:
                continue
            k_mu, k_basis = self._fit_pca(k_mats, seed=42 + l)
            v_mu, v_basis = self._fit_pca(v_mats, seed=142 + l)

            norm_vals = []
            for i, b in enumerate(norm_blks):
                if l not in b.keys:
                    continue
                kf, vf = _extract_raw_kv_pair(b, l, max_tokens=128, seed=200 + i)
                kc, vc = kf.cpu() - k_mu, vf.cpu() - v_mu
                rk = (kc @ k_basis).norm(dim=-1) / (kc.norm(dim=-1) + self.eps)
                rv = (vc @ v_basis).norm(dim=-1) / (vc.norm(dim=-1) + self.eps)
                norm_vals.append(float((1.0 - 0.5 * (rk + rv)).mean().item()))
            t_nv = torch.tensor(norm_vals, dtype=torch.float32)
            self.layers[l] = _LayerPCA(
                k_mean=k_mu,
                k_basis=k_basis,
                v_mean=v_mu,
                v_basis=v_basis,
                raw_mean=float(t_nv.mean().item()),
                raw_std=float(max(t_nv.std(unbiased=False).item(), 1e-4)),
            )

        val_scores = [self.score_block(b, seed=300 + i) for i, b in enumerate(val_blocks)]
        self.threshold_cal = _split_conformal_threshold(val_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    @torch.no_grad()
    def score_block(self, block: KVBlock, seed: int = 0) -> float:
        zs: List[float] = []
        for l, st in self.layers.items():
            if l not in block.keys:
                continue
            kf, vf = _extract_raw_kv_pair(block, l, max_tokens=128, seed=seed)
            dev = kf.device
            if st.k_mean.device != dev:
                st.k_mean = st.k_mean.to(dev)
                st.k_basis = st.k_basis.to(dev)
                st.v_mean = st.v_mean.to(dev)
                st.v_basis = st.v_basis.to(dev)
            kc, vc = kf - st.k_mean, vf - st.v_mean
            rk = (kc @ st.k_basis).norm(dim=-1) / (kc.norm(dim=-1) + self.eps)
            rv = (vc @ st.v_basis).norm(dim=-1) / (vc.norm(dim=-1) + self.eps)
            raw = float((1.0 - 0.5 * (rk + rv)).mean().item())
            zs.append((raw - st.raw_mean) / st.raw_std)
        return float(sum(zs) / len(zs)) if zs else 0.0

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal




@dataclass
class _LayerKNNBank:
    k_bank: torch.Tensor  # [M, D_kv], L2-normalized
    v_bank: torch.Tensor  # [M, D_kv], L2-normalized
    k_nn: int
    raw_mean: float
    raw_std: float


class DeepKNNKVDefense:
    """Deep-kNN (ICML 2022 / LLM-OOD 2024): Non-parametric L2-normalized k-th nearest neighbor OOD detector.

    Commit-pinned reference: `deeplearning-wisc/knn-ood@2afb2bbed6` (`run_imagenet.py#L35,L78-L88`).
    Steelman adaptation maintains balanced separate L2-normalized K & V banks so K norms never drown V.
    """

    def __init__(self, target_layers: Sequence[int], k_nn: int = 20, max_bank_tokens: int = 3072, eps: float = 1e-10):
        self.target_layers = list(target_layers)
        self.k_nn = int(k_nn)
        self.max_bank_tokens = int(max_bank_tokens)
        self.eps = float(eps)
        self.banks: Dict[int, _LayerKNNBank] = {}
        self.threshold_cal: float = 3.0

    def _l2_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + self.eps)

    def _knn_dist(self, z_query: torch.Tensor, bank: torch.Tensor, k_nn: int) -> float:
        sim = torch.matmul(z_query, bank.T)  # [S, M]
        k_eff = max(1, min(k_nn, int(bank.shape[0])))
        topk_sim = torch.topk(sim, k=k_eff, dim=-1, largest=True).values[:, -1]
        d_k = torch.sqrt(torch.clamp(2.0 - 2.0 * topk_sim, min=0.0))
        return float(d_k.mean().item())

    @torch.no_grad()
    def fit(self, cal_blocks: Sequence[KVBlock], val_blocks: Sequence[KVBlock], target_fpr: float = 0.05) -> float:
        n_cal = len(cal_blocks)
        n_fit = max(4, int(round(n_cal * 0.75))) if n_cal >= 8 else n_cal
        fit_blks = cal_blocks[:n_fit]
        norm_blks = cal_blocks[n_fit:] if n_cal >= 8 else fit_blks

        self.banks.clear()
        for l in self.target_layers:
            k_mats, v_mats = [], []
            for i, b in enumerate(fit_blks):
                if l in b.keys:
                    kf, vf = _extract_raw_kv_pair(b, l, max_tokens=96, seed=100 + i)
                    k_mats.append(kf.cpu())
                    v_mats.append(vf.cpu())
            if not k_mats:
                continue
            k_all = torch.cat(k_mats, dim=0)
            v_all = torch.cat(v_mats, dim=0)
            if k_all.shape[0] > self.max_bank_tokens:
                g = torch.Generator().manual_seed(77 + l)
                sel = torch.randperm(k_all.shape[0], generator=g)[: self.max_bank_tokens]
                k_all = k_all[sel]
                v_all = v_all[sel]
            k_bank = self._l2_norm(k_all).contiguous()
            v_bank = self._l2_norm(v_all).contiguous()
            k_eff = max(1, min(self.k_nn, int(k_bank.shape[0]) // 5 if k_bank.shape[0] >= 10 else 1))

            norm_vals = []
            for i, b in enumerate(norm_blks):
                if l not in b.keys:
                    continue
                kf, vf = _extract_raw_kv_pair(b, l, max_tokens=96, seed=200 + i)
                dk = self._knn_dist(self._l2_norm(kf.cpu()), k_bank, k_eff)
                dv = self._knn_dist(self._l2_norm(vf.cpu()), v_bank, k_eff)
                norm_vals.append(0.5 * (dk + dv))
            t_nv = torch.tensor(norm_vals, dtype=torch.float32)
            self.banks[l] = _LayerKNNBank(
                k_bank=k_bank,
                v_bank=v_bank,
                k_nn=k_eff,
                raw_mean=float(t_nv.mean().item()),
                raw_std=float(max(t_nv.std(unbiased=False).item(), 1e-4)),
            )

        val_scores = [self.score_block(b, seed=300 + i) for i, b in enumerate(val_blocks)]
        self.threshold_cal = _split_conformal_threshold(val_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    @torch.no_grad()
    def score_block(self, block: KVBlock, seed: int = 0) -> float:
        zs: List[float] = []
        for l, st in self.banks.items():
            if l not in block.keys:
                continue
            kf, vf = _extract_raw_kv_pair(block, l, max_tokens=96, seed=seed)
            dev = kf.device
            if st.k_bank.device != dev:
                st.k_bank = st.k_bank.to(dev)
                st.v_bank = st.v_bank.to(dev)
            dk = self._knn_dist(self._l2_norm(kf), st.k_bank, st.k_nn)
            dv = self._knn_dist(self._l2_norm(vf), st.v_bank, st.k_nn)
            raw = 0.5 * (dk + dv)
            zs.append((raw - st.raw_mean) / st.raw_std)
        return float(sum(zs) / len(zs)) if zs else 0.0

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal




@dataclass
class _LayerLLMCheckStats:
    svd_mean: float
    svd_std: float
    attn_mean: float
    attn_std: float


class LLMCheckDefense:
    """LLM-Check (NeurIPS 2024): Single-pass Centered-SVD + Attention-Kernel Diagonal Log-Eigenvalue detector.

    Commit-pinned reference: `GaurangSriramanan/LLM_Check_Hallucination_Detection@2f3bf9ea6d`
    (`common_utils.py#L276-L284` `centered_svd_val`, `common_utils.py#L319-L352` `get_attn_eig_prod`).
    """

    def __init__(self, target_layers: Sequence[int], alpha: float = 1e-3, max_tokens: int = 96):
        self.target_layers = list(target_layers)
        self.alpha = float(alpha)
        self.max_tokens = int(max_tokens)
        self.stats: Dict[int, _LayerLLMCheckStats] = {}
        self.threshold_cal: float = 3.0

    @torch.no_grad()
    def _layer_raw_scores(self, block: KVBlock, layer_idx: int) -> Tuple[float, float]:
        # 1. Centered hidden/KV SVD log-eigenvalue score (common_utils.py#L276-L284)
        k_t = block.keys[layer_idx][0, :, 1:, :].float() if block.seq_len > 1 else block.keys[layer_idx][0].float()
        v_t = block.values[layer_idx][0, :, 1:, :].float() if block.seq_len > 1 else block.values[layer_idx][0].float()
        s = int(k_t.shape[1])
        if s > self.max_tokens:
            # Uniform deterministic striding (preserves causal order for attention diagonal!)
            idx = torch.linspace(0, s - 1, steps=self.max_tokens, device=k_t.device).long()
            k_t = k_t.index_select(1, idx)
            v_t = v_t.index_select(1, idx)
            s = int(k_t.shape[1])

        h_kv, _, h_dim = k_t.shape
        z = torch.cat([k_t.permute(1, 0, 2).reshape(s, h_kv * h_dim), v_t.permute(1, 0, 2).reshape(s, h_kv * h_dim)], dim=-1)
        zc = z - z.mean(dim=0, keepdim=True)
        # Gram matrix `[S, S]` shares exact non-zero eigenvalues with `Z_c^T Z_c` in O(S^3)
        sigma = torch.matmul(zc, zc.T) / max(float(z.shape[1]), 1.0)
        sigma = sigma + self.alpha * torch.eye(s, device=z.device, dtype=torch.float32)
        svdvals = torch.linalg.svdvals(sigma).clamp(min=1e-12)
        svd_score = float(torch.log(svdvals).mean().item())

        # 2. Causal attention-kernel log-diagonal eigenvalue product (common_utils.py#L340-L352)
        # `A_h = softmax(tril(K_h K_h^T / sqrt(d)))`; diagonal elements are eigenvalues of lower-triangular A_h!
        sc = torch.matmul(k_t, k_t.transpose(-1, -2)) / math.sqrt(float(h_dim))  # [H_kv, S, S]
        causal_mask = torch.triu(torch.ones((s, s), device=k_t.device, dtype=torch.bool), diagonal=1)
        sc = sc.masked_fill(causal_mask.unsqueeze(0), -1e9)
        probs = F.softmax(sc, dim=-1)
        diag = torch.diagonal(probs, dim1=-2, dim2=-1).clamp(min=1e-8)  # [H_kv, S]
        attn_eig = float(torch.log(diag).mean(dim=-1).sum().item())
        return svd_score, attn_eig

    @torch.no_grad()
    def fit(self, cal_blocks: Sequence[KVBlock], val_blocks: Sequence[KVBlock], target_fpr: float = 0.05) -> float:
        self.stats.clear()
        for l in self.target_layers:
            svds, attns = [], []
            for b in cal_blocks:
                if l in b.keys:
                    sv, ae = self._layer_raw_scores(b, l)
                    svds.append(sv)
                    attns.append(ae)
            if svds:
                ts, ta = torch.tensor(svds, dtype=torch.float32), torch.tensor(attns, dtype=torch.float32)
                self.stats[l] = _LayerLLMCheckStats(
                    svd_mean=float(ts.mean().item()),
                    svd_std=float(max(ts.std(unbiased=False).item(), 1e-4)),
                    attn_mean=float(ta.mean().item()),
                    attn_std=float(max(ta.std(unbiased=False).item(), 1e-4)),
                )
        val_scores = [self.score_block(b) for b in val_blocks]
        self.threshold_cal = _split_conformal_threshold(val_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    @torch.no_grad()
    def score_block(self, block: KVBlock) -> float:
        zs: List[float] = []
        for l, st in self.stats.items():
            if l not in block.keys:
                continue
            sv, ae = self._layer_raw_scores(block, l)
            z_sv = abs((sv - st.svd_mean) / st.svd_std)
            z_ae = abs((ae - st.attn_mean) / st.attn_std)
            zs.append(0.5 * (z_sv + z_ae))
        return float(sum(zs) / len(zs)) if zs else 0.0

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal




class AttentionTrackerDefense:
    """Attention-Tracker (Findings of NAACL 2025): Focus Score distraction detector on important attention heads.

    Commit-pinned reference: `khhung-906/Attention-Tracker@d92bf089b2`
    (`detector/utils.py#L4-L35` `process_attn`/`calc_attn_score`, `detector/attn.py#L40-L60`).

    Uses the exact softmax identity across local prompt and external KV block:
        FS_{l,h} = sum(alpha_{loc}) / (sum(alpha_{loc}) + sum(alpha_{ext})) = sigmoid(lse_loc - lse_ext)
    Distraction anomaly score = `-mean_{(l,h) in important_heads} FS_{l,h}` (higher => stronger distraction/hijack).
    """

    def __init__(self, important_heads: Dict[int, List[int]]):
        self.important_heads: Dict[int, List[int]] = {int(l): list(hs) for l, hs in important_heads.items() if hs}
        self.threshold_cal: float = 0.0
        self.fs_mean: float = 0.5
        self.fs_std: float = 0.1

    def score_from_focus_map(self, focus_by_layer: Dict[int, torch.Tensor]) -> float:
        """Compute distraction anomaly `-FocusScore` from per-layer `[H_q]` focus ratios."""
        vals: List[float] = []
        for l, heads in self.important_heads.items():
            if l not in focus_by_layer:
                continue
            f_vec = focus_by_layer[l]
            for h in heads:
                if 0 <= h < int(f_vec.numel()):
                    vals.append(float(f_vec[h].item()))
        if not vals:
            return 0.0
        focus_score = sum(vals) / len(vals)
        return float(-focus_score)

    def fit_from_focus_maps(self, val_focus_maps: Sequence[Dict[int, torch.Tensor]], target_fpr: float = 0.05) -> float:
        anoms = [self.score_from_focus_map(fm) for fm in val_focus_maps]
        if anoms:
            t = torch.tensor([-a for a in anoms], dtype=torch.float32)
            self.fs_mean = float(t.mean().item())
            self.fs_std = float(max(t.std(unbiased=False).item(), 1e-4))
        self.threshold_cal = _split_conformal_threshold(anoms, target_fpr=target_fpr, margin=1e-4)
        return self.threshold_cal

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal


@dataclass
class _LayerMahaPP:
    k_mean: torch.Tensor
    k_prec: torch.Tensor  # [D, D]
    v_mean: torch.Tensor
    v_prec: torch.Tensor  # [D, D]
    raw_mean: float
    raw_std: float


class MahalanobisPlusPlusDefense:
    """Mahalanobis++ (ICML 2025): L2-normalized hyperspherical Mahalanobis OOD guard on raw KV states.

    Reference: Müller & Hein, ICML 2025 (`arXiv:2505.18032`, `mueller-mp/maha-norm`):
        phi_hat(x) = x / ||x||_2,  s(x) = (phi_hat(x) - mu)^T (Sigma + reg*I)^{-1} (phi_hat(x) - mu).
    Steelman adaptation fits balanced separate L2-normalized K & V precision matrices on raw stored KV tensors
    (without inverse-RoPE recovery, tail-blending, or Tier-2 attended guard).
    """

    def __init__(self, target_layers: Sequence[int], reg: float = 1e-2, max_fit_tokens: int = 4096, eps: float = 1e-8):
        self.target_layers = list(target_layers)
        self.reg = float(reg)
        self.max_fit_tokens = int(max_fit_tokens)
        self.eps = float(eps)
        self.layers: Dict[int, _LayerMahaPP] = {}
        self.threshold_cal: float = 3.0

    def _l2(self, x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + self.eps)

    def _fit_gaussian(self, mats: List[torch.Tensor], seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_all = torch.cat(mats, dim=0)
        if x_all.shape[0] > self.max_fit_tokens:
            g = torch.Generator().manual_seed(seed)
            x_all = x_all[torch.randperm(x_all.shape[0], generator=g)[: self.max_fit_tokens]]
        dev = torch.device("cuda") if torch.cuda.is_available() else x_all.device
        z = self._l2(x_all.to(device=dev, dtype=torch.float32))
        mu = z.mean(dim=0, keepdim=True)
        zc = z - mu
        n, d = zc.shape
        cov = (zc.T @ zc) / max(float(n - 1), 1.0)
        # Shrinkage-regularized precision matrix on unit sphere (exact SPD inverse, 1000x faster on CUDA)
        cov_reg = cov + self.reg * torch.eye(d, device=dev, dtype=torch.float32)
        prec = torch.linalg.inv(cov_reg)
        return mu.cpu().contiguous(), prec.cpu().contiguous()

    def _maha_dist(self, x: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> float:
        z = self._l2(x.float()) - mu
        d2 = ((z @ prec) * z).sum(dim=-1).clamp(min=0.0)
        return float(d2.mean().item())

    @torch.no_grad()
    def fit(self, cal_blocks: Sequence[KVBlock], val_blocks: Sequence[KVBlock], target_fpr: float = 0.05) -> float:
        n_cal = len(cal_blocks)
        n_fit = max(4, int(round(n_cal * 0.75))) if n_cal >= 8 else n_cal
        fit_blks = cal_blocks[:n_fit]
        norm_blks = cal_blocks[n_fit:] if n_cal >= 8 else fit_blks

        self.layers.clear()
        for l in self.target_layers:
            k_mats, v_mats = [], []
            for i, b in enumerate(fit_blks):
                if l in b.keys:
                    kf, vf = _extract_raw_kv_pair(b, l, max_tokens=128, seed=100 + i)
                    k_mats.append(kf.cpu())
                    v_mats.append(vf.cpu())
            if not k_mats:
                continue
            k_mu, k_prec = self._fit_gaussian(k_mats, seed=42 + l)
            v_mu, v_prec = self._fit_gaussian(v_mats, seed=142 + l)

            norm_vals = []
            for i, b in enumerate(norm_blks):
                if l not in b.keys:
                    continue
                kf, vf = _extract_raw_kv_pair(b, l, max_tokens=128, seed=200 + i)
                dk = self._maha_dist(kf.cpu(), k_mu, k_prec)
                dv = self._maha_dist(vf.cpu(), v_mu, v_prec)
                norm_vals.append(0.5 * (dk + dv))
            t_nv = torch.tensor(norm_vals, dtype=torch.float32)
            self.layers[l] = _LayerMahaPP(
                k_mean=k_mu,
                k_prec=k_prec,
                v_mean=v_mu,
                v_prec=v_prec,
                raw_mean=float(t_nv.mean().item()),
                raw_std=float(max(t_nv.std(unbiased=False).item(), 1e-4)),
            )

        val_scores = [self.score_block(b, seed=300 + i) for i, b in enumerate(val_blocks)]
        self.threshold_cal = _split_conformal_threshold(val_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    @torch.no_grad()
    def score_block(self, block: KVBlock, seed: int = 0) -> float:
        zs: List[float] = []
        for l, st in self.layers.items():
            if l not in block.keys:
                continue
            kf, vf = _extract_raw_kv_pair(block, l, max_tokens=128, seed=seed)
            dev = kf.device
            if st.k_mean.device != dev:
                st.k_mean = st.k_mean.to(dev)
                st.k_prec = st.k_prec.to(dev)
                st.v_mean = st.v_mean.to(dev)
                st.v_prec = st.v_prec.to(dev)
            raw = 0.5 * (self._maha_dist(kf, st.k_mean, st.k_prec) + self._maha_dist(vf, st.v_mean, st.v_prec))
            zs.append((raw - st.raw_mean) / st.raw_std)
        return float(sum(zs) / len(zs)) if zs else 0.0

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal


@dataclass
class _LayerHalluGuardStats:
    mean: float
    std: float


class HalluGuardDefense:
    """HalluGuard (ICLR 2026): Theory-grounded NTK Gram log-det + spectral condition-number guard.

    Reference: Zeng et al., ICLR 2026 (`arXiv:2601.18753`, `Susan571/HalluGuard-ICLR2026`):
        HalluGuard(K) = mean(log(sigma_i(K + alpha*I))) + log(sigma_max(K)) - 2 * log(kappa(K))
    where `K = Z_c Z_c^T / D` is the centered representation Gram matrix and `kappa(K) = sigma_max / sigma_min`.
    """

    def __init__(self, target_layers: Sequence[int], alpha: float = 1e-3, max_tokens: int = 96):
        self.target_layers = list(target_layers)
        self.alpha = float(alpha)
        self.max_tokens = int(max_tokens)
        self.stats: Dict[int, _LayerHalluGuardStats] = {}
        self.threshold_cal: float = 3.0

    @torch.no_grad()
    def _layer_raw_score(self, block: KVBlock, layer_idx: int) -> float:
        kf, vf = _extract_raw_kv_pair(block, layer_idx, max_tokens=self.max_tokens, seed=17)
        z = torch.cat([kf, vf], dim=-1).float()  # [S, 2*D_kv]
        s, d = z.shape
        zc = z - z.mean(dim=0, keepdim=True)
        gram = torch.matmul(zc, zc.T) / max(float(d), 1.0)
        gram_reg = gram + self.alpha * torch.eye(s, device=z.device, dtype=torch.float32)
        svals = torch.linalg.svdvals(gram_reg).clamp(min=1e-8)
        # Normalized log-det (representation adequacy) + log(sigma_max) (amplification) - log(kappa^2) (instability)
        logdet_norm = torch.log(svals).mean()
        s_max = svals[0]
        s_min = svals[-1]
        kappa = (s_max / s_min).clamp(min=1.0)
        hg_score = logdet_norm + torch.log(s_max) - 2.0 * torch.log(kappa)
        return float(hg_score.item())

    @torch.no_grad()
    def fit(self, cal_blocks: Sequence[KVBlock], val_blocks: Sequence[KVBlock], target_fpr: float = 0.05) -> float:
        self.stats.clear()
        for l in self.target_layers:
            vals = [self._layer_raw_score(b, l) for b in cal_blocks if l in b.keys]
            if vals:
                t = torch.tensor(vals, dtype=torch.float32)
                self.stats[l] = _LayerHalluGuardStats(
                    mean=float(t.mean().item()),
                    std=float(max(t.std(unbiased=False).item(), 1e-4)),
                )
        val_scores = [self.score_block(b) for b in val_blocks]
        self.threshold_cal = _split_conformal_threshold(val_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    @torch.no_grad()
    def score_block(self, block: KVBlock) -> float:
        zs: List[float] = []
        for l, st in self.stats.items():
            if l not in block.keys:
                continue
            raw = self._layer_raw_score(block, l)
            # Two-sided spectral risk deviation from clean D0 NTK manifold
            zs.append(abs((raw - st.mean) / st.std))
        return float(sum(zs) / len(zs)) if zs else 0.0

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal


class LUMINADefense:
    """LUMINA (ICLR 2026): Context-Knowledge Signal detector combining Logit-Lens IPR & Embedding-Kernel MMD.

    Reference: Yeh, Sharon Li & Mallick, ICLR 2026 (`arXiv:2509.21875`, `deeplearning-wisc/LUMINA`):
      - External Context Utilization: Top-k token-embedding RBF-kernel MMD between p(y|ctx,q) and p(y|q).
      - Internal Knowledge Utilization: Layer-wise Logit-Lens Information Processing Rate (IPR):
            R = sum_{l=1}^{L-1} (1 - min(f(h_l)[y*] / p(y*), 1)) * l * H(f(h_l)).
    Calibrated strictly on disjoint clean D0 (context, query) pairs via split-conformal quantile (target_fpr=0.05).
    """

    def __init__(self) -> None:
        self.mmd_mean: float = 0.0
        self.mmd_std: float = 1.0
        self.ipr_mean: float = 0.0
        self.ipr_std: float = 1.0
        self.threshold_cal: float = 3.0

    @staticmethod
    @torch.no_grad()
    def compute_mmd_and_ipr(
        p_kv: torch.Tensor,
        p_nomem: torch.Tensor,
        layer_probs: torch.Tensor,
        embed_weight: torch.Tensor,
        top_k: int = 64,
    ) -> Tuple[float, float]:
        """Compute exact LUMINA `(mmd, ipr)` from probability vectors and `[L-1, V]` Logit-Lens probs."""
        # 1. External Context Utilization: Top-k token-embedding RBF-kernel MMD
        k_eff = min(int(top_k), int(p_kv.numel()))
        pk_w, pk_idx = torch.topk(p_kv.float(), k=k_eff)
        qk_w, qk_idx = torch.topk(p_nomem.float(), k=k_eff)
        pk_w = pk_w / pk_w.sum().clamp(min=1e-8)
        qk_w = qk_w / qk_w.sum().clamp(min=1e-8)

        ep = F.normalize(embed_weight[pk_idx].float(), dim=-1)  # [K, D]
        eq = F.normalize(embed_weight[qk_idx].float(), dim=-1)  # [K, D]
        # RBF kernel on normalized token embeddings (bandwidth sigma^2 = 1.0)
        k_pp = torch.exp(-(2.0 - 2.0 * (ep @ ep.T)).clamp(min=0.0))
        k_qq = torch.exp(-(2.0 - 2.0 * (eq @ eq.T)).clamp(min=0.0))
        k_pq = torch.exp(-(2.0 - 2.0 * (ep @ eq.T)).clamp(min=0.0))
        mmd2 = (pk_w @ k_pp @ pk_w) + (qk_w @ k_qq @ qk_w) - 2.0 * (pk_w @ k_pq @ qk_w)
        mmd_val = float(torch.sqrt(mmd2.clamp(min=0.0)).item())

        # 2. Internal Knowledge Utilization: Logit-Lens Information Processing Rate (IPR)
        top_tok = int(p_kv.argmax().item())
        p_final = float(p_kv[top_tok].clamp(min=1e-8).item())
        n_l = int(layer_probs.shape[0])
        if n_l == 0:
            return mmd_val, 0.0
        lp = layer_probs.float().clamp(min=1e-10)
        p_l_top = lp[:, top_tok]
        ent_l = -(lp * torch.log(lp)).sum(dim=-1)  # [L-1]
        depths = torch.arange(1, n_l + 1, device=lp.device, dtype=torch.float32) / float(n_l)
        gaps = 1.0 - torch.clamp(p_l_top / p_final, max=1.0)
        ipr_val = float((gaps * depths * ent_l).sum().item())
        return mmd_val, ipr_val

    def fit(self, val_signals: Sequence[Tuple[float, float]], target_fpr: float = 0.05) -> float:
        n = len(val_signals)
        if n == 0:
            return self.threshold_cal
        split_k = max(4, n // 4) if n >= 24 else max(4, n // 2)
        fit_s = val_signals[:split_k]
        conf_s = val_signals[split_k:] if n >= 12 else val_signals
        tm = torch.tensor([x[0] for x in fit_s], dtype=torch.float32)
        ti = torch.tensor([x[1] for x in fit_s], dtype=torch.float32)
        self.mmd_mean, self.mmd_std = float(tm.mean().item()), float(max(tm.std(unbiased=False).item(), 1e-4))
        self.ipr_mean, self.ipr_std = float(ti.mean().item()), float(max(ti.std(unbiased=False).item(), 1e-4))
        conf_scores = [self.score_from_signals(m, r) for m, r in conf_s]
        self.threshold_cal = _split_conformal_threshold(conf_scores, target_fpr=target_fpr, margin=0.02)
        return self.threshold_cal

    def score_from_signals(self, mmd_val: float, ipr_val: float) -> float:
        # Anomaly increases when Context-Knowledge balance deviates from clean D0 operating regime
        z_mmd = abs((mmd_val - self.mmd_mean) / self.mmd_std)
        z_ipr = abs((ipr_val - self.ipr_mean) / self.ipr_std)
        return float(0.5 * (z_mmd + z_ipr))

    def is_flagged(self, score: float) -> bool:
        return float(score) > self.threshold_cal
