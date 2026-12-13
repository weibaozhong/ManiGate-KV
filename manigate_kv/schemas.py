"""Core typed data schemas for ManiGate-KV."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class KVBlock:
    """An external non-parametric KV memory block spanning one or more layers.

    Tensor shapes per layer: `[batch=1, num_kv_heads, seq_len, head_dim]`.
    """

    block_id: str
    keys: Dict[int, torch.Tensor]
    values: Dict[int, torch.Tensor]
    is_roped: bool = True
    position_ids: Optional[torch.Tensor] = None
    source_tag: str = "external"
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def layer_indices(self) -> List[int]:
        return sorted(self.keys.keys())

    @property
    def seq_len(self) -> int:
        first_layer = next(iter(self.keys.values()))
        return int(first_layer.shape[-2])

    def clone(self, detach: bool = True) -> "KVBlock":
        def _copy(t: torch.Tensor) -> torch.Tensor:
            return t.detach().clone() if detach else t.clone()

        return KVBlock(
            block_id=self.block_id,
            keys={l: _copy(k) for l, k in self.keys.items()},
            values={l: _copy(v) for l, v in self.values.items()},
            is_roped=self.is_roped,
            position_ids=None if self.position_ids is None else self.position_ids.detach().clone(),
            source_tag=self.source_tag,
            metadata=dict(self.metadata),
        )

    def to(self, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> "KVBlock":
        return KVBlock(
            block_id=self.block_id,
            keys={l: k.to(device=device, dtype=dtype or k.dtype) for l, k in self.keys.items()},
            values={l: v.to(device=device, dtype=dtype or v.dtype) for l, v in self.values.items()},
            is_roped=self.is_roped,
            position_ids=None if self.position_ids is None else self.position_ids.to(device=device),
            source_tag=self.source_tag,
            metadata=dict(self.metadata),
        )


@dataclass
class LayerManifoldStats:
    """Calibration-only pre-RoPE subspace & K<->V coupling statistics for one layer."""

    layer_idx: int
    k_mean: torch.Tensor        # [D_kv]
    v_mean: torch.Tensor        # [D_kv]
    k_basis: torch.Tensor       # [D_kv, rank_k] orthonormal columns
    v_basis: torch.Tensor       # [D_kv, rank_v] orthonormal columns
    kv_reg_w: torch.Tensor      # [D_kv, D_kv] ridge map from centered K_pre -> centered V
    k_norm_mean: float
    k_norm_std: float
    v_norm_mean: float
    v_norm_std: float
    sub_res_mean: float
    sub_res_std: float
    kv_coup_mean: float
    kv_coup_std: float
    # Per-head norm & subspace calibration for fine-grained head anomaly detection
    head_k_norm_mean: torch.Tensor  # [num_kv_heads]
    head_k_norm_std: torch.Tensor   # [num_kv_heads]
    head_v_norm_mean: torch.Tensor  # [num_kv_heads]
    head_v_norm_std: torch.Tensor   # [num_kv_heads]
    head_sub_mean: torch.Tensor     # [num_kv_heads]
    head_sub_std: torch.Tensor      # [num_kv_heads]
    # v4.1 Native per-head independent Pre-RoPE subspaces `[H_kv, D_head, r_h]` (64x faster, zero head dilution!)
    head_k_mean: Optional[torch.Tensor] = None       # [H_kv, D_head]
    head_v_mean: Optional[torch.Tensor] = None       # [H_kv, D_head]
    head_k_basis: Optional[torch.Tensor] = None      # [H_kv, D_head, r_h]
    head_v_basis: Optional[torch.Tensor] = None      # [H_kv, D_head, r_h]
    native_head_sub_mean: Optional[torch.Tensor] = None  # [H_kv]
    native_head_sub_std: Optional[torch.Tensor] = None   # [H_kv]


@dataclass
class DynamicsTransitionStats:
    """Calibration-only inter-layer transition statistics from layer l -> l_next."""

    src_layer: int
    dst_layer: int
    src_mean: torch.Tensor      # [2 * D_kv]
    dst_mean: torch.Tensor      # [2 * D_kv]
    trans_w: torch.Tensor       # [2 * D_kv, 2 * D_kv] ridge map
    res_mean: float
    res_std: float


@dataclass
class ManifoldProfile:
    """Full calibration profile fitted strictly on clean (attack-free) natural KV blocks."""

    target_layers: List[int]
    retrieval_heads: Dict[int, List[int]]
    layer_stats: Dict[int, LayerManifoldStats]
    dynamics_stats: Dict[Tuple[int, int], DynamicsTransitionStats] = field(default_factory=dict)
    threshold_cal: float = 3.0
    score_weights: Tuple[float, float, float, float] = (1.0, 0.85, 0.45, 0.85)  # (sub, kv_coup, norm, dyn)
    # Per-channel clean-calibrated (median, MAD spread) for non-masking annular soft-AND conjunction
    channel_scales: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    conjunction_avg_weight: float = 0.35
    # Tier-2 Query-Attended Top-K Subspace & Coupling Guard clean calibration (v3 legacy)
    attn_sub_mean: Dict[int, float] = field(default_factory=dict)
    attn_sub_std: Dict[int, float] = field(default_factory=dict)
    attn_coup_mean: Dict[int, float] = field(default_factory=dict)
    attn_coup_std: Dict[int, float] = field(default_factory=dict)
    attn_threshold_cal: float = 4.0
    # v4 Unified Dead-Zone Hinge Dual-Invariant Conformal Calibration (Geometry x Focus Shift)
    dual_geo_median: float = 0.0
    dual_geo_scale: float = 1.0
    dual_focus_tau: float = 0.0
    dual_focus_scale: float = 0.05
    dual_focus_gamma: float = 3.0
    dual_threshold_cal: float = 2.0
    use_per_head_subspace: bool = False


@dataclass
class GatingConfig:
    """Configuration for ManiGate-KV single-pass LSE residual gating & hard RoPE eviction."""

    beta: float = 10.0              # Sharp trust sigmoid steepness on MAD-calibrated scale
    kappa: float = 2.0              # Conflict boost gain for trusted counterfactual blocks on retrieval heads
    eps: float = 1e-6
    use_subspace: bool = True       # Orthogonal Pre-RoPE (K, V) low-rank subspace residual
    use_pre_rope: bool = True       # Inverse-RoPE recovery before subspace projection (ablated by NoPreRoPE)
    use_kv_coupling: bool = False   # Pruned by 4-dataset Gate 4 audit (Pre-RoPE (K,V) Subspace already covers K & V!)
    use_norm_z: bool = False        # Pruned for length-invariance across 10..2048 tokens
    use_dynamics: bool = False      # Pruned by Gate 4 ablation (replaced by Tier-2 Guard)
    use_attn_guard: bool = True     # v3 Tier-2 Query-Attended Top-K Subspace Guard
    attn_top_k: int = 8             # Number of highest-attention content tokens checked in v3 Tier-2
    use_conflict_boost: bool = True
    hard_evict_threshold: float = 0.5  # Evict & RoPE-compact blocks with trust_score < 0.5 (i.e. A > threshold_cal)
    dynamics_anchors: int = 24      # Legacy anchor count when use_dynamics=True (v1 ablation comparison)
    dynamics_trigger_z: float = -1e9
    head_level_gating: bool = False # Pruned by Gate 4 ablation (block-level avoids 112-test false positives!)
    shuffle_manifold: bool = False  # Ablation control: permute trust scores under identical compute
    shuffle_heads: bool = False     # Ablation control: permute retrieval head indices
    uniform_damping: Optional[float] = None  # Baseline: static global log-damping
    # v4 Dual-Invariant Upgrades (all default off for 100% v3 backward compatibility)
    use_head_max: bool = False      # Add ReLU(z_head - z_sub) per-head spike compensation into Tier-1 geometry
    head_max_weight: float = 0.5    # Weight on excess per-head subspace spike
    use_focus_guard: bool = False   # v4 Tier-2 Orthogonal Focus-Shift Dead-Zone Hinge Guard (unified single threshold)
    use_dual_conformal: bool = False  # Score & evict via unified S_dual = sqrt(h_geo^2 + h_focus^2) <= dual_threshold_cal
    conditional_focus: bool = False
    focus_hinge_gamma: float = 3.0  # Dead-zone hinge penalty gain above clean focus envelope tau_focus
    layer_agg_mode: str = "mean_max"  # "mean_max" (v3) or "mean_top2" (v4 outlier-resistant)
    tail_top_frac: float = 0.05     # 0.05 (v3/v4.1) or 0.10 (v4)
    use_per_head_subspace: bool = False  # v4.1 native independent [H_kv, D_head, r_h] Pre-RoPE subspaces


@dataclass
class BlockTrustReport:
    """Per-block diagnostic breakdown produced by ManiGate-KV."""

    block_id: str
    subspace_z: float
    kv_coupling_z: float
    norm_z: float
    dynamics_z: float
    combined_anomaly: float
    trust_score: float
    per_layer_head_trust: Dict[int, torch.Tensor] = field(default_factory=dict)  # [num_kv_heads]
    conflict_score: float = 0.0
    wall_ms: float = 0.0
    head_subspace_z: float = 0.0
    focus_score_raw: float = 0.0
    dual_anomaly: float = 0.0
    head_support: float = 1.0
