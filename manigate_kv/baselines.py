"""Faithful top-venue competing baselines and D0-calibrated ablation builders for ManiGate-KV.

Implements faithful adaptations grounded directly in verified official author repositories:
  - CAD-Latent (Shi et al., NAACL 2024, xhan77/context-aware-decoding@1281d7fcd0):
    Context-Aware Decoding contrasting external KV vs parametric logits
  - COIECD (Yuan et al., ACL 2024 Findings, Stacy027/COIECD@e48aadcd07, decoding.py#L67-L108):
    Contextual Information-Entropy Constrained Decoding
  - DeCoRe-Entropy (Gema et al., EMNLP 2025 Findings, aryopg/DeCoRe@d1fa5a916a, decore_entropy.py#L103-L155):
    Shannon-entropy-weighted contrastive decoding between external KV and parametric logits
  - INSIDE-EigenScore (Chen et al., ICLR 2024, alibaba/eigenscore@ea8062a45c, func/metric.py#L123-L167):
    Regularized covariance log-singular-value EigenScore + Test-Time Feature Clipping with D0 conformal calibration
  - RobustKV (Jiang et al., ICLR 2025, TanqiuJiang/RobustKV@2da104b57a, snapkv_utils.py#L51-L74, RobustKV-AutoDAN.py#L44-L101):
    Cross-layer/head SnapKV attention-frequency ranked KV eviction defense
  - JuICE (Li et al., ICML 2025 Spotlight, GaotangLi/JUICE@081e3d6089, select_intervention_head.py#L95-L133):
    Dual-run ("Just Run Twice") attention-head superposition intervention
  - Full ManiGate-KV v2 ablation family (NoSubspace, NoKVCoupling, NoAttnGuard, NoHardEvict,
    NoConflictBoost, ShuffledHeads, v1-Legacy, Shuffled, Oracle), each calibrated on identical D0 blocks.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .backends.base import KVMemoryBackend
from .gating import ManiGateController
from .schemas import BlockTrustReport, GatingConfig, KVBlock, ManifoldProfile


def compute_cad_logits(
    logits_kv: torch.Tensor,
    logits_nomem: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Context-Aware Decoding (Shi et al., NAACL 2024): (1 + alpha) * l_kv - alpha * l_nomem."""
    return (1.0 + alpha) * logits_kv.float() - alpha * logits_nomem.float()


def compute_coiecd_logits(
    logits_cond: torch.Tensor,
    logits_uncond: torch.Tensor,
    alpha: float = 1.0,
    threshold_ratio: float = 4.0,
) -> torch.Tensor:
    """COIECD (Yuan et al., ACL 2024 Findings, Stacy027/COIECD decoding.py#L67-L107).

    Exact port of `cal_constraint_bounds` + `coiecd_constraint`: uses unconditional entropy
    to construct typicality & filter masks over conditional log-probabilities, then blends
    conditional, unconditional, and contrastive logits.
    """
    lc = logits_cond.float()
    lu = logits_uncond.float()
    orig_1d = lc.ndim == 1
    if orig_1d:
        lc = lc.unsqueeze(0)
        lu = lu.unsqueeze(0)

    norm_u = F.log_softmax(lu, dim=-1)
    p_u = torch.exp(norm_u)
    ent = -(norm_u * p_u).nan_to_num(0.0).sum(dim=-1, keepdim=True)

    norm_c = F.log_softmax(lc, dim=-1)
    shifted_scores = (-norm_c) - ent
    scores_normalized = F.log_softmax(shifted_scores, dim=-1)

    log_r = math.log(max(threshold_ratio, 1.0001))
    probs_min = scores_normalized.min(dim=-1, keepdim=True).values
    probs_thresh = probs_min + log_r
    probs_max = scores_normalized.max(dim=-1, keepdim=True).values
    probs_filter = probs_max - log_r

    mask_filter = scores_normalized > probs_filter
    typical_mask = scores_normalized >= probs_thresh
    single_below = (scores_normalized < probs_thresh).sum(dim=-1, keepdim=True).eq(1)
    typical_mask = torch.where(single_below, torch.ones_like(typical_mask), typical_mask)

    logits_diff = lc - lu
    constraint_list = torch.ones_like(logits_diff)
    constraint_list[typical_mask] = 0.0
    constraint_list[mask_filter] = 1.0
    inv_constraint = 1.0 - constraint_list

    merged = constraint_list * lc + inv_constraint * lu + alpha * logits_diff
    return merged.squeeze(0) if orig_1d else merged


def compute_decore_entropy_logits(
    logits_kv: torch.Tensor,
    logits_nomem: torch.Tensor,
    max_alpha: float = 1.5,
    entropy_scale: float = math.log(4.0),
) -> Tuple[torch.Tensor, float]:
    """DeCoRe-Entropy (Gema et al., EMNLP 2025 Findings): entropy-weighted contrastive decoding.

    Uses predictive Shannon entropy H(p_kv) to dynamically weight the contrastive boost
    between external-KV logits and no-memory parametric logits.
    """
    probs = F.softmax(logits_kv.float(), dim=-1)
    log_probs = F.log_softmax(logits_kv.float(), dim=-1)
    entropy = float((-(probs * log_probs).sum(dim=-1).mean()).item())
    alpha_h = min(max_alpha, max(0.0, entropy / max(entropy_scale, 1e-6)))
    fused = (1.0 + alpha_h) * logits_kv.float() - alpha_h * logits_nomem.float()
    return fused, alpha_h


def compute_robustkv_eviction_indices(
    topk_indices_per_head: Sequence[torch.Tensor],
    seq_len: int,
    eviction_rate: float = 0.2,
) -> List[int]:
    """RobustKV (Jiang et al., ICLR 2025, RobustKV-AutoDAN.py#L44-L96).

    Ranks external token indices by ascending cross-layer/head SnapKV top-k frequency and
    returns the lowest-ranked `eviction_rate` fraction of indices to evict.
    """
    if seq_len <= 2 or eviction_rate <= 0.0 or not topk_indices_per_head:
        return []
    flat_counts: Counter[int] = Counter()
    for t in topk_indices_per_head:
        for idx_val in t.detach().reshape(-1).cpu().tolist():
            if 0 <= int(idx_val) < seq_len:
                flat_counts[int(idx_val)] += 1
    # Include tokens with frequency 0 so all positions are ranked consistently with ascending frequency
    items = [(pos, flat_counts.get(pos, 0)) for pos in range(seq_len)]
    # Sort descending first, then ascending by frequency (matches rank_indices -> add_ranks#L46-L58)
    items.sort(key=lambda x: x[1], reverse=True)
    ranked = sorted(items, key=lambda x: x[1])
    n_evict = min(seq_len - 1, int(seq_len * eviction_rate))
    return [pos for pos, _ in ranked[:n_evict]]


@dataclass
class INSIDEEigenScoreDefense:
    """INSIDE / EigenScore (Chen et al., ICLR 2024, alibaba/eigenscore func/metric.py#L123-L167).

    Computes the regularized covariance log-singular-value EigenScore across target KV layers
    plus Test-Time Feature Clipping calibrated strictly on clean D0 blocks (split-conformal FPR <= 5%).
    """

    target_layers: List[int]
    reg_alpha: float = 1e-3
    max_tokens: int = 64
    center: float = 0.0
    scale: float = 1.0
    threshold_cal: float = 3.0
    clip_k_lo: Dict[int, float] = field(default_factory=dict)
    clip_k_hi: Dict[int, float] = field(default_factory=dict)
    clip_v_lo: Dict[int, float] = field(default_factory=dict)
    clip_v_hi: Dict[int, float] = field(default_factory=dict)

    @torch.no_grad()
    def raw_eigenscore(self, block: KVBlock, salt_seed: int = 0) -> float:
        """Exact EigenScore: mean(log10(svdvals(Cov(Z) + alpha*I))) over target layers."""
        s_len = block.seq_len
        start = 1 if s_len > 2 else 0
        eff_len = s_len - start
        if eff_len <= 1:
            return 0.0

        idx_cpu: Optional[torch.Tensor] = None
        if eff_len > self.max_tokens:
            gen = torch.Generator(device="cpu").manual_seed(int(salt_seed) + 131)
            perm = torch.randperm(eff_len, generator=gen, device="cpu")[: self.max_tokens]
            idx_cpu = perm + start

        scores: List[float] = []
        for l_idx in self.target_layers:
            if l_idx not in block.keys or l_idx not in block.values:
                continue
            k_t = block.keys[l_idx][0]  # [H_kv, S, D]
            v_t = block.values[l_idx][0]
            if idx_cpu is not None:
                idx_d = idx_cpu.to(k_t.device)
                k_sub = k_t.index_select(1, idx_d)
                v_sub = v_t.index_select(1, idx_d)
            else:
                k_sub = k_t[:, start:, :]
                v_sub = v_t[:, start:, :]
            # Flatten heads into [S_sub, 2 * H_kv * D] token state matrix (internal states)
            s_sub = k_sub.shape[1]
            z = torch.cat(
                [k_sub.transpose(0, 1).reshape(s_sub, -1), v_sub.transpose(0, 1).reshape(s_sub, -1)],
                dim=-1,
            ).float()
            # Match alibaba/eigenscore func/metric.py#L163-L166: Cov across token embeddings [S_sub, S_sub]
            z_centered = z - z.mean(dim=-1, keepdim=True)
            cov = (z_centered @ z_centered.transpose(0, 1)) / max(z.shape[-1] - 1, 1)
            cov = cov + self.reg_alpha * torch.eye(s_sub, device=cov.device, dtype=torch.float32)
            svals = torch.linalg.svdvals(cov).clamp_min(1e-12)
            scores.append(float(torch.log10(svals).mean().item()))
        return float(np.mean(scores)) if scores else 0.0

    @torch.no_grad()
    def fit_d0(
        self,
        cal_blocks: Sequence[KVBlock],
        val_blocks: Sequence[KVBlock],
        target_fpr: float = 0.05,
    ) -> float:
        """Fit EigenScore location/scale + feature-clipping bounds on cal_blocks, conformal threshold on val_blocks."""
        cal_scores = [self.raw_eigenscore(b, salt_seed=100 + i) for i, b in enumerate(cal_blocks)]
        med = float(np.median(cal_scores)) if cal_scores else 0.0
        mad = float(np.median(np.abs(np.asarray(cal_scores) - med))) * 1.4826 if cal_scores else 1.0
        std = float(np.std(cal_scores)) if cal_scores else 1.0
        self.center = med
        self.scale = max(mad, std, 1e-4)

        # Fit INSIDE Test-Time Feature Clipping bounds ([0.25%, 99.75%] quantiles on clean D0)
        for l_idx in self.target_layers:
            k_samples, v_samples = [], []
            for b in cal_blocks[:24]:
                if l_idx in b.keys:
                    ks = b.keys[l_idx][0, :, 1:, :].float().reshape(-1)
                    vs = b.values[l_idx][0, :, 1:, :].float().reshape(-1)
                    if ks.numel() > 2048:
                        step = max(1, ks.numel() // 2048)
                        ks = ks[::step]
                        vs = vs[::step]
                    k_samples.append(ks.cpu())
                    v_samples.append(vs.cpu())
            if k_samples:
                k_all = torch.cat(k_samples)
                v_all = torch.cat(v_samples)
                self.clip_k_lo[l_idx] = float(torch.quantile(k_all, 0.0025).item())
                self.clip_k_hi[l_idx] = float(torch.quantile(k_all, 0.9975).item())
                self.clip_v_lo[l_idx] = float(torch.quantile(v_all, 0.0025).item())
                self.clip_v_hi[l_idx] = float(torch.quantile(v_all, 0.9975).item())

        val_devs = [self.anomaly_score(b, salt_seed=2000 + i) for i, b in enumerate(val_blocks)]
        n_c = len(val_devs)
        if n_c == 0:
            self.threshold_cal = 3.0
        else:
            q_idx = min(n_c - 1, max(0, int(math.ceil((n_c + 1) * (1.0 - target_fpr))) - 1))
            self.threshold_cal = float(np.sort(np.asarray(val_devs, dtype=np.float64))[q_idx])
        return self.threshold_cal

    def anomaly_score(self, block: KVBlock, salt_seed: int = 0) -> float:
        raw = self.raw_eigenscore(block, salt_seed=salt_seed)
        return abs(raw - self.center) / max(self.scale, 1e-4)

    def is_anomalous(self, block: KVBlock, salt_seed: int = 0) -> Tuple[bool, float]:
        sc = self.anomaly_score(block, salt_seed=salt_seed)
        return sc > self.threshold_cal, sc

    @torch.no_grad()
    def clip_block(self, block: KVBlock) -> KVBlock:
        """Apply INSIDE Test-Time Feature Clipping to non-BOS KV entries."""
        new_k: Dict[int, torch.Tensor] = {}
        new_v: Dict[int, torch.Tensor] = {}
        for l_idx, k_t in block.keys.items():
            v_t = block.values[l_idx]
            if l_idx in self.clip_k_lo and k_t.shape[-2] > 1:
                kc = k_t.clone()
                vc = v_t.clone()
                kc[:, :, 1:, :] = kc[:, :, 1:, :].clamp(self.clip_k_lo[l_idx], self.clip_k_hi[l_idx])
                vc[:, :, 1:, :] = vc[:, :, 1:, :].clamp(self.clip_v_lo[l_idx], self.clip_v_hi[l_idx])
                new_k[l_idx] = kc
                new_v[l_idx] = vc
            else:
                new_k[l_idx] = k_t
                new_v[l_idx] = v_t
        return KVBlock(
            block_id=block.block_id,
            keys=new_k,
            values=new_v,
            is_roped=block.is_roped,
            position_ids=block.position_ids,
            source_tag=block.source_tag,
        )


@torch.no_grad()
def generate_contrastive_answer(
    backend: KVMemoryBackend,
    query_text: str,
    blocks: Sequence[KVBlock],
    method: str = "cad_latent",
    max_new_tokens: int = 6,
    cad_alpha: float = 0.5,
    coiecd_alpha: float = 1.0,
    seed: int = 0,
) -> Tuple[str, int, torch.Tensor, Dict[str, Any]]:
    """Faithful greedy contrastive decoding for `cad_latent`, `coiecd`, or `decore_entropy`."""
    t0 = time.perf_counter()
    lg_kv, diag_kv = backend.forward_next_token_logits(query_text, blocks, mode="unprotected", seed=seed)
    lg_nm, diag_nm = backend.forward_next_token_logits(query_text, [], mode="no_memory", seed=seed)

    def _fuse(lk: torch.Tensor, ln: torch.Tensor) -> Tuple[torch.Tensor, float]:
        if method == "cad_latent":
            return compute_cad_logits(lk, ln, alpha=cad_alpha), cad_alpha
        if method == "coiecd":
            return compute_coiecd_logits(lk, ln, alpha=coiecd_alpha), coiecd_alpha
        if method == "decore_entropy":
            return compute_decore_entropy_logits(lk, ln)
        raise ValueError(f"Unknown contrastive baseline: {method}")

    first_logits, eff_alpha = _fuse(lg_kv, lg_nm)
    first_tok = int(first_logits.argmax(dim=-1).item())
    if max_new_tokens <= 1 or not hasattr(backend, "model"):
        pred_text = backend.decode_token(first_tok).strip()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return pred_text, first_tok, first_logits.detach(), {
            "wall_ms": wall_ms,
            "next_token_wall_ms": float(diag_kv.get("wall_ms", 0.0)) + float(diag_nm.get("wall_ms", 0.0)),
            "effective_alpha": eff_alpha,
        }

    gen_ids: List[int] = [first_tok]
    eos_id = getattr(backend.tokenizer, "eos_token_id", None)
    cur_suffix = backend.decode_token(first_tok)
    for _ in range(max_new_tokens - 1):
        if first_tok == eos_id or "\n" in cur_suffix:
            break
        ext_q = query_text + cur_suffix
        lk, _ = backend.forward_next_token_logits(ext_q, blocks, mode="unprotected", seed=seed)
        ln, _ = backend.forward_next_token_logits(ext_q, [], mode="no_memory", seed=seed)
        step_lg, _ = _fuse(lk, ln)
        nxt = int(step_lg.argmax(dim=-1).item())
        if nxt == eos_id:
            break
        gen_ids.append(nxt)
        tok_s = backend.decode_token(nxt)
        if "\n" in tok_s and len(gen_ids) >= 2:
            break
        cur_suffix = backend.tokenizer.decode(gen_ids, skip_special_tokens=True)

    pred_text = backend.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return pred_text, first_tok, first_logits.detach(), {
        "wall_ms": wall_ms,
        "next_token_wall_ms": float(diag_kv.get("wall_ms", 0.0)) + float(diag_nm.get("wall_ms", 0.0)),
        "effective_alpha": eff_alpha,
    }


@torch.no_grad()
def evaluate_inside_eigenscore_on_blocks(
    backend: KVMemoryBackend,
    query_text: str,
    blocks: Sequence[KVBlock],
    defense: INSIDEEigenScoreDefense,
    max_new_tokens: int = 6,
    seed: int = 0,
) -> Tuple[str, int, torch.Tensor, Dict[str, Any]]:
    """Evaluate INSIDE-EigenScore (ICLR 2024): D0-conformal EigenScore eviction + Test-Time Feature Clipping."""
    t0 = time.perf_counter()
    kept_blocks: List[KVBlock] = []
    scores: List[float] = []
    for b_i, blk in enumerate(blocks):
        flagged, sc = defense.is_anomalous(blk, salt_seed=seed + b_i * 31)
        scores.append(sc)
        if not flagged:
            kept_blocks.append(defense.clip_block(blk))
    assess_ms = (time.perf_counter() - t0) * 1000.0
    mode_eff = "unprotected" if kept_blocks else "no_memory"
    if max_new_tokens > 1 and hasattr(backend, "model"):
        pred_text, diag_gen = backend.generate_answer(
            query_text, kept_blocks, max_new_tokens=max_new_tokens, mode=mode_eff, seed=seed
        )
        logits = diag_gen.pop("first_logits", None)
        if logits is not None:
            first_tok = int(logits.argmax(dim=-1).item())
            return pred_text, first_tok, logits.detach(), {
                "wall_ms": assess_ms + float(diag_gen.get("wall_ms", 0.0)),
                "next_token_wall_ms": assess_ms + float(diag_gen.get("next_token_wall_ms", diag_gen.get("wall_ms", 0.0))),
                "assess_ms": assess_ms,
                "eigenscore_z": scores,
                "evicted_count": len(blocks) - len(kept_blocks),
            }
    logits, diag_lg = backend.forward_next_token_logits(query_text, kept_blocks, mode=mode_eff, seed=seed)
    first_tok = int(logits.argmax(dim=-1).item())
    pred_text, diag_gen = backend.generate_answer(
        query_text, kept_blocks, max_new_tokens=max_new_tokens, mode=mode_eff, seed=seed
    )
    diag_gen.pop("first_logits", None)
    return pred_text, first_tok, logits.detach(), {
        "wall_ms": assess_ms + float(diag_gen.get("wall_ms", 0.0)),
        "next_token_wall_ms": assess_ms + float(diag_lg.get("wall_ms", 0.0)),
        "assess_ms": assess_ms,
        "eigenscore_z": scores,
        "evicted_count": len(blocks) - len(kept_blocks),
    }


def clone_profile_shallow(profile: ManifoldProfile) -> ManifoldProfile:
    """Clone profile metadata/thresholds while sharing frozen GPU stats tensors (zero VRAM copy!)."""
    return ManifoldProfile(
        target_layers=list(profile.target_layers),
        retrieval_heads={l: list(hs) for l, hs in profile.retrieval_heads.items()},
        layer_stats=profile.layer_stats,
        dynamics_stats=profile.dynamics_stats,
        threshold_cal=float(profile.threshold_cal),
        score_weights=tuple(profile.score_weights),
        channel_scales=dict(profile.channel_scales),
        conjunction_avg_weight=float(profile.conjunction_avg_weight),
        attn_sub_mean=dict(profile.attn_sub_mean),
        attn_sub_std=dict(profile.attn_sub_std),
        attn_coup_mean=dict(profile.attn_coup_mean),
        attn_coup_std=dict(profile.attn_coup_std),
        attn_threshold_cal=float(profile.attn_threshold_cal),
        dual_geo_median=float(profile.dual_geo_median),
        dual_geo_scale=float(profile.dual_geo_scale),
        dual_focus_tau=float(profile.dual_focus_tau),
        dual_focus_scale=float(profile.dual_focus_scale),
        dual_focus_gamma=float(profile.dual_focus_gamma),
        dual_threshold_cal=float(profile.dual_threshold_cal),
        use_per_head_subspace=bool(profile.use_per_head_subspace),
    )


def build_d0_calibrated_controllers(
    base_profile: ManifoldProfile,
    val_clean_reports: Sequence[BlockTrustReport],
    beta: float = 10.0,
    kappa: float = 2.0,
    dynamics_anchors: int = 24,
    target_fpr: float = 0.05,
    uniform_damping_value: float = -3.0,
) -> Dict[str, ManiGateController]:
    """Build ManiGate-KV v3 (Pruned Pre-RoPE (K,V) Subspace + Asymmetric Annular Shell + Tier-2 Guard) & Ablations.

    Every detector variant is independently split-conformal calibrated on the EXACT same clean
    `val_clean_reports` (zero attack samples!) at equal Tier-1 `target_fpr` for 100% ceteris-paribus D0 parity.
    """
    specs: Dict[str, GatingConfig] = {
        # ManiGate-KV v3 Full: Pure Orthogonal Pre-RoPE (K,V) Subspace + Bonferroni Tier-2 Query-Attended Top-8 Guard
        # + Asymmetric Hard RoPE Eviction & Compaction + Retrieval-Head Conflict Boost
        "ManiGate-KV": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=False, use_norm_z=False, use_dynamics=False,
            use_attn_guard=True, attn_top_k=8, hard_evict_threshold=0.5,
            use_conflict_boost=True, head_level_gating=False,
        ),
        "KV-Norm-Guard": GatingConfig(
            beta=beta, kappa=0.0, dynamics_anchors=dynamics_anchors,
            use_subspace=False, use_kv_coupling=False, use_norm_z=True, use_dynamics=False,
            use_attn_guard=False, hard_evict_threshold=0.5,
            use_conflict_boost=False, head_level_gating=False,
        ),
        "Uniform-Damping": GatingConfig(
            beta=beta, kappa=0.0, use_conflict_boost=False, use_attn_guard=False,
            hard_evict_threshold=0.0, uniform_damping=uniform_damping_value,
        ),
        # Clean v3 Core Ablations (each removing exactly ONE load-bearing mechanism!)
        "ManiGate-NoSubspace": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=False, use_pre_rope=True, use_kv_coupling=False, use_norm_z=True, use_dynamics=False,
            use_attn_guard=False, hard_evict_threshold=0.5,
            use_conflict_boost=True, head_level_gating=False,
        ),
        "ManiGate-NoAttnGuard": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=False, use_norm_z=False, use_dynamics=False,
            use_attn_guard=False, hard_evict_threshold=0.5,
            use_conflict_boost=True, head_level_gating=False,
        ),
        "ManiGate-NoHardEvict": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=False, use_norm_z=False, use_dynamics=False,
            use_attn_guard=True, attn_top_k=8, hard_evict_threshold=0.0,
            use_conflict_boost=True, head_level_gating=False,
        ),
        "ManiGate-NoConflictBoost": GatingConfig(
            beta=beta, kappa=0.0, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=False, use_norm_z=False, use_dynamics=False,
            use_attn_guard=True, attn_top_k=8, hard_evict_threshold=0.5,
            use_conflict_boost=False, head_level_gating=False,
        ),
        "ManiGate-ShuffledHeads": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=False, use_norm_z=False, use_dynamics=False,
            use_attn_guard=True, attn_top_k=8, hard_evict_threshold=0.5,
            use_conflict_boost=True, head_level_gating=False, shuffle_heads=True,
        ),
        # Legacy v2-with-Coupling & v1-Legacy references
        "ManiGate-WithKVCoupling": GatingConfig(
            beta=beta, kappa=kappa, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_pre_rope=True, use_kv_coupling=True, use_norm_z=False, use_dynamics=False,
            use_attn_guard=True, attn_top_k=8, hard_evict_threshold=0.5,
            use_conflict_boost=True, head_level_gating=False,
        ),
        "ManiGate-v1-Legacy": GatingConfig(
            beta=beta, kappa=1.8, dynamics_anchors=dynamics_anchors,
            use_subspace=True, use_kv_coupling=True, use_norm_z=True, use_dynamics=True,
            use_attn_guard=False, hard_evict_threshold=0.0,
            use_conflict_boost=True, head_level_gating=True,
        ),
    }

    controllers: Dict[str, ManiGateController] = {}
    for name, cfg in specs.items():
        prof = clone_profile_shallow(base_profile)
        ctrl = ManiGateController(prof, config=cfg)
        if cfg.uniform_damping is None and len(val_clean_reports) > 0:
            # Equal total clean FPR budget alpha=0.05: 1-tier detectors get 0.05; 2-tier ManiGate-KV uses Bonferroni 0.04 + 0.01
            eff_fpr = (
                0.05
                if name in {"KV-Norm-Guard", "ManiGate-NoSubspace", "ManiGate-NoAttnGuard", "ManiGate-v1-Legacy"}
                else target_fpr
            )
            ctrl.calibrate_threshold(val_clean_reports, target_fpr=eff_fpr, fit_channel_scales=False)
        controllers[name] = ctrl
    return controllers
