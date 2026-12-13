"""Signal B: Randomized-Salt Sparse Anchor Inter-Layer Dynamics Consistency.

For natural forward passes of a frozen Transformer, adjacent-layer pre-RoPE
representations y_t^(l) = [K_pre,t^(l); V_t^(l)] follow a tight cross-layer
transition law y_t^(l_next) ≈ T_{l -> l_next}(y_t^(l)).

Checking only m << L randomly-salted anchor positions per block keeps overhead
O(m / L) while breaking partial-layer hijacks and forcing white-box adaptive
attackers to jointly solve coupled multi-layer constraints.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .manifold import _fit_orthonormal_basis, _fit_ridge, _tail_blend, flatten_kv_heads
from .schemas import DynamicsTransitionStats


def _stack_kv(k_pre: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Stack pre-RoPE K and V into `[B * S, 2 * D_kv]` float32."""
    return torch.cat([flatten_kv_heads(k_pre), flatten_kv_heads(v)], dim=-1)


class DynamicsCalibrator:
    """Fits and scores sparse inter-layer KV transition consistency."""

    def __init__(self, ridge: float = 8e-2, rank_ratio: float = 0.2, max_rank: int = 128, eps: float = 1e-6) -> None:
        self.ridge = ridge
        self.rank_ratio = rank_ratio
        self.max_rank = max_rank
        self.eps = eps

    def fit_transition(
        self,
        src_layer: int,
        dst_layer: int,
        src_keys: Sequence[torch.Tensor],
        src_values: Sequence[torch.Tensor],
        dst_keys: Sequence[torch.Tensor],
        dst_values: Sequence[torch.Tensor],
        norm_src_keys: Optional[Sequence[torch.Tensor]] = None,
        norm_src_values: Optional[Sequence[torch.Tensor]] = None,
        norm_dst_keys: Optional[Sequence[torch.Tensor]] = None,
        norm_dst_values: Optional[Sequence[torch.Tensor]] = None,
    ) -> DynamicsTransitionStats:
        """Fit low-rank bottleneck ridge transition map y^(src) -> y^(dst) strictly from clean KV blocks."""
        src_list = [_stack_kv(k, v) for k, v in zip(src_keys, src_values)]
        dst_list = [_stack_kv(k, v) for k, v in zip(dst_keys, dst_values)]
        x_all = torch.cat(src_list, dim=0)
        y_all = torch.cat(dst_list, dim=0)

        x_mean = x_all.mean(dim=0)
        y_mean = y_all.mean(dim=0)
        xc = x_all - x_mean
        yc = y_all - y_mean
        # Low-rank source bottleneck prevents N < 2*D_kv overfitting completely!
        src_basis = _fit_orthonormal_basis(xc, self.rank_ratio, self.max_rank)
        w_low = _fit_ridge(xc @ src_basis, yc, ridge=self.ridge)
        trans_w = (src_basis @ w_low).contiguous()

        if norm_src_keys and norm_src_values and norm_dst_keys and norm_dst_values and len(norm_src_keys) >= 3:
            eval_src = [_stack_kv(k, v) for k, v in zip(norm_src_keys, norm_src_values)]
            eval_dst = [_stack_kv(k, v) for k, v in zip(norm_dst_keys, norm_dst_values)]
        else:
            eval_src = src_list
            eval_dst = dst_list

        block_res: List[float] = []
        for x_b, y_b in zip(eval_src, eval_dst):
            res_val = self._transition_error(x_b, y_b, x_mean, y_mean, trans_w)
            block_res.append(res_val)

        t = torch.tensor(block_res, dtype=torch.float32)
        return DynamicsTransitionStats(
            src_layer=src_layer,
            dst_layer=dst_layer,
            src_mean=x_mean.cpu(),
            dst_mean=y_mean.cpu(),
            trans_w=trans_w.cpu(),
            res_mean=float(t.mean().item()),
            res_std=float(t.std(unbiased=False).clamp(min=1e-4).item()),
        )

    def _transition_error_tensor(
        self,
        x_b: torch.Tensor,
        y_b: torch.Tensor,
        x_mean: torch.Tensor,
        y_mean: torch.Tensor,
        trans_w: torch.Tensor,
    ) -> torch.Tensor:
        xc = x_b - x_mean
        yc = y_b - y_mean
        y_hat = xc @ trans_w
        err = (yc - y_hat).norm(dim=-1) / (yc.norm(dim=-1) + self.eps)
        return _tail_blend(err, top_frac=0.05)

    def _transition_error(
        self,
        x_b: torch.Tensor,
        y_b: torch.Tensor,
        x_mean: torch.Tensor,
        y_mean: torch.Tensor,
        trans_w: torch.Tensor,
    ) -> float:
        return float(self._transition_error_tensor(x_b, y_b, x_mean, y_mean, trans_w).item())

    @torch.no_grad()
    def score_transition_tensor(
        self,
        stats: DynamicsTransitionStats,
        src_k_pre: torch.Tensor,
        src_v: torch.Tensor,
        dst_k_pre: torch.Tensor,
        dst_v: torch.Tensor,
        num_anchors: int = 24,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """GPU-async zero-sync transition consistency z-score tensor."""
        device = src_k_pre.device
        seq_len = int(src_k_pre.shape[-2])
        low = 1 if seq_len > 1 else 0
        pool = seq_len - low

        if 0 < num_anchors < pool:
            perm = torch.randperm(pool, generator=generator, device="cpu")[:num_anchors] + low
            idx = perm.to(device=device)
            sk = src_k_pre.index_select(-2, idx)
            sv = src_v.index_select(-2, idx)
            dk = dst_k_pre.index_select(-2, idx)
            dv = dst_v.index_select(-2, idx)
            skip_bos = False
        else:
            sk, sv, dk, dv = src_k_pre, src_v, dst_k_pre, dst_v
            skip_bos = True

        if stats.src_mean.device != device:
            stats.src_mean = stats.src_mean.to(device)
            stats.dst_mean = stats.dst_mean.to(device)
            stats.trans_w = stats.trans_w.to(device)

        x_b = torch.cat([flatten_kv_heads(sk, skip_bos=skip_bos), flatten_kv_heads(sv, skip_bos=skip_bos)], dim=-1)
        y_b = torch.cat([flatten_kv_heads(dk, skip_bos=skip_bos), flatten_kv_heads(dv, skip_bos=skip_bos)], dim=-1)
        err = self._transition_error_tensor(x_b, y_b, stats.src_mean, stats.dst_mean, stats.trans_w)
        return (err - stats.res_mean) / stats.res_std

    @torch.no_grad()
    def score_transition(
        self,
        stats: DynamicsTransitionStats,
        src_k_pre: torch.Tensor,
        src_v: torch.Tensor,
        dst_k_pre: torch.Tensor,
        dst_v: torch.Tensor,
        num_anchors: int = 24,
        generator: Optional[torch.Generator] = None,
    ) -> float:
        """Evaluate transition consistency z-score on `num_anchors` randomly-salted tokens (excluding BOS)."""
        return float(
            self.score_transition_tensor(
                stats, src_k_pre, src_v, dst_k_pre, dst_v, num_anchors=num_anchors, generator=generator
            ).item()
        )
