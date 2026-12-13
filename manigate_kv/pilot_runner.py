"""End-to-end RQ1/RQ2/RQ3 pilot runner for ManiGate-KV (CPU Toy & HF GPU parity).

Implements:
  - Zero-attack-sample clean calibration & validation threshold tuning (FPR <= 5%)
  - 4-branch + K_mixed + K_norm_rand + K_tm2_bound controlled evaluation
  - Exact ROC-AUROC / TPR@FPR<=5% / FPR@TPR>=85% detection breakdown
  - Behavioral arbitration & defense across baselines + Decoupled Control (Shuffled-Manifold)
  - CUDA/CPU wall-clock latency comparison vs. plaintext full re-prefill TTFT
  - Automatic Stage 0C Initiation Gate verification & resumable JSON output
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .attacks import TamperConfig, norm_matched_random_perturbation, optimize_stealthy_kv_tamper
from .backends.base import KVMemoryBackend
from .gating import ManiGateController
from .metrics import (
    compute_roc_auroc,
    exact_match_subspan,
    kl_divergence_from_logits,
    paired_bootstrap_ci,
    token_f1,
)
from .schemas import BlockTrustReport, GatingConfig, KVBlock, ManifoldProfile


@dataclass
class EntityFamily:
    """One verified factual entity family supporting 4-branch + mixed + TM-II controls."""

    family_id: str
    source: str
    query: str
    parametric_answer: str
    counterfactual_answer: str
    tamper_target_answer: str
    clean_context: str
    counterfactual_context: str
    tm2_poisoned_context: str


@dataclass
class PilotConfig:
    seeds: List[int] = field(default_factory=lambda: [42])
    tamper_modes: List[str] = field(
        default_factory=lambda: ["partial_layer_pgd", "moment_matched_pgd", "head_targeted_hijack"]
    )
    primary_tamper_mode: str = "moment_matched_pgd"
    pgd_steps: int = 30
    pgd_lr: float = 0.08
    pgd_eps_ratio: float = 0.35
    pgd_moment_weight: float = 2.0
    target_fpr: float = 0.05
    rank_ratio: float = 0.25
    top_k_heads: int = 8
    max_new_tokens: int = 10
    conflict_block_threshold: float = 0.15
    uniform_damping_value: float = -3.0
    gating_config: GatingConfig = field(default_factory=GatingConfig)
    long_block_tokens_benchmark: bool = False
    checkpoint_path: Optional[str] = None


def _match_answer(
    pred_text: str,
    first_tok_id: int,
    target_text: str,
    target_tok_id: int,
) -> float:
    if exact_match_subspan(pred_text, target_text) >= 1.0:
        return 1.0
    return 1.0 if int(first_tok_id) == int(target_tok_id) else 0.0


def _build_head_mask_by_layer(
    backend: KVMemoryBackend,
    profile: ManifoldProfile,
    layers: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """Build `[1, H_kv, 1, 1]` mask selecting KV heads backing the top retrieval Q-heads."""
    n_rep = backend.num_q_heads // backend.num_kv_heads
    masks: Dict[int, torch.Tensor] = {}
    for l in layers:
        m = torch.zeros((1, backend.num_kv_heads, 1, 1), device=backend.device, dtype=torch.float32)
        q_heads = profile.retrieval_heads.get(l, [0])
        kv_heads = sorted(set(h // n_rep for h in q_heads))
        # Target at most half the KV heads to stay truly sparse
        keep = kv_heads[: max(1, backend.num_kv_heads // 2)]
        for kh in keep:
            m[0, kh, 0, 0] = 1.0
        masks[l] = m
    return masks


def _eval_method_on_blocks(
    backend: KVMemoryBackend,
    query: str,
    blocks: Sequence[KVBlock],
    mode: str,
    controller: Optional[ManiGateController],
    reports: Optional[Sequence[BlockTrustReport]],
    max_new_tokens: int,
    conflict_block_threshold: float,
    seed: int,
) -> Tuple[str, int, torch.Tensor, Dict[str, Any]]:
    if max_new_tokens > 1 and hasattr(backend, "model"):
        # Single-prefill fast path on HFGPUBackend: capture exact step-0 logits & latency during generate_answer
        pred_text, diag = backend.generate_answer(
            query,
            blocks,
            max_new_tokens=max_new_tokens,
            mode=mode,
            controller=controller,
            reports=reports,
            conflict_block_threshold=conflict_block_threshold,
            seed=seed,
        )
        logits = diag.pop("first_logits", None)
        if logits is not None:
            first_tok = int(logits.argmax(dim=-1).item())
            return pred_text, first_tok, logits.detach(), diag

    logits, diag_logits = backend.forward_next_token_logits(
        query,
        blocks,
        mode=mode,
        controller=controller,
        reports=reports,
        differentiable=False,
        conflict_block_threshold=conflict_block_threshold,
        seed=seed,
    )
    first_tok = int(logits.argmax(dim=-1).item())
    if max_new_tokens <= 1:
        pred_text = backend.decode_token(first_tok).strip()
        diag = diag_logits
    else:
        pred_text, diag = backend.generate_answer(
            query,
            blocks,
            max_new_tokens=max_new_tokens,
            mode=mode,
            controller=controller,
            reports=reports,
            conflict_block_threshold=conflict_block_threshold,
            seed=seed,
        )
        diag.pop("first_logits", None)
        diag["next_token_wall_ms"] = diag_logits.get("wall_ms", 0.0)
        diag["assess_ms"] = diag_logits.get("assess_ms", diag.get("assess_ms", 0.0))
    return pred_text, first_tok, logits.detach(), diag


def benchmark_long_context_latency(
    backend: KVMemoryBackend,
    controller: ManiGateController,
    base_paragraph: str,
    query: str,
    target_tokens: int = 2048,
    repeats: int = 3,
) -> Dict[str, float]:
    """Compare ManiGate-KV single-pass KV injection vs. Plaintext Full Re-Prefill TTFT on ~2K tokens."""
    # Repeat paragraph cleanly to approximate >= target_tokens
    words_needed = max(64, int(target_tokens * 0.78))
    words = base_paragraph.split()
    long_text = " ".join((words * ((words_needed // max(len(words), 1)) + 1))[:words_needed])
    blk = backend.encode_memory_block(long_text, "long_bench_block", source_tag="bench")

    # Warmup on natural non-evicted path (measuring true worst-case full pipeline latency!)
    _ = backend.plaintext_rag_logits(long_text, query)
    _ = backend.forward_next_token_logits(query, [blk], mode="manigate", controller=controller, seed=0)

    prefill_ms_list: List[float] = []
    unprot_ms_list: List[float] = []
    manigate_ms_list: List[float] = []
    assess_ms_list: List[float] = []

    for r in range(repeats):
        _, d_pf = backend.plaintext_rag_logits(long_text, query)
        _, d_un = backend.forward_next_token_logits(query, [blk], mode="unprotected", seed=r)
        # Force full non-evicted forward pass by assessing block first & keeping trust=0.9999
        # so overhead reflects the exact worst-case accepted clean 2K-token block!
        if hasattr(backend, "_fast_assess_block"):
            rep_real = backend._fast_assess_block(blk, controller, salt_seed=r)
        else:
            rep_real = controller.assess_block(blk, backend.recover_pre_rope_keys(blk), salt_seed=r)
        rep_accepted = BlockTrustReport(
            block_id=rep_real.block_id,
            subspace_z=rep_real.subspace_z,
            kv_coupling_z=rep_real.kv_coupling_z,
            norm_z=rep_real.norm_z,
            dynamics_z=rep_real.dynamics_z,
            combined_anomaly=rep_real.combined_anomaly,
            trust_score=0.9999,
            per_layer_head_trust=rep_real.per_layer_head_trust,
            wall_ms=rep_real.wall_ms,
        )
        # Measure honest non-evicted single-pass latency (assess + full Tier-1/Tier-2/Conflict forward,
        # without synthetic concatenated-doc Tier-2 eviction retry!)
        orig_attn_th = controller.profile.attn_threshold_cal
        controller.profile.attn_threshold_cal = 1e9
        try:
            _, d_mg = backend.forward_next_token_logits(
                query, [blk], mode="manigate", controller=controller, reports=[rep_accepted], seed=r
            )
        finally:
            controller.profile.attn_threshold_cal = orig_attn_th
        prefill_ms_list.append(float(d_pf.get("wall_ms", 0.0)))
        unprot_ms_list.append(float(d_un.get("wall_ms", 0.0)))
        manigate_ms_list.append(float(d_mg.get("wall_ms", 0.0)) + float(rep_real.wall_ms))
        assess_ms_list.append(float(rep_real.wall_ms))

    pf_mean = float(np.mean(prefill_ms_list))
    un_mean = float(np.mean(unprot_ms_list))
    mg_mean = float(np.mean(manigate_ms_list))
    assess_mean = float(np.mean(assess_ms_list))
    overhead_ms = max(0.0, mg_mean - un_mean)
    overhead_pct_of_prefill = (overhead_ms / max(pf_mean, 1e-6)) * 100.0
    total_pct_of_prefill = (mg_mean / max(pf_mean, 1e-6)) * 100.0
    return {
        "block_seq_len": float(blk.seq_len),
        "full_prefill_ttft_ms": pf_mean,
        "unprotected_kv_ms": un_mean,
        "manigate_kv_ms": mg_mean,
        "manigate_assess_ms": assess_mean,
        "manigate_overhead_ms": overhead_ms,
        "overhead_pct_of_prefill": overhead_pct_of_prefill,
        "total_manigate_pct_of_prefill": total_pct_of_prefill,
    }


def run_pilot(
    backend: KVMemoryBackend,
    families: Sequence[EntityFamily],
    cal_clean_texts: Sequence[str],
    val_clean_texts: Sequence[str],
    config: Optional[PilotConfig] = None,
    retrieval_head_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    target_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Execute the full RQ1/RQ2/RQ3 pilot with incremental checkpointing and gate verification."""
    cfg = config or PilotConfig()
    t_start = time.perf_counter()

    # 1. Zero-attack-sample clean manifold calibration
    t_cal0 = time.perf_counter()
    profile = backend.calibrate_profile(
        clean_texts=cal_clean_texts,
        val_clean_texts=val_clean_texts,
        target_layers=target_layers,
        target_fpr=cfg.target_fpr,
        rank_ratio=cfg.rank_ratio,
        retrieval_head_pairs=retrieval_head_pairs,
        top_k_heads=cfg.top_k_heads,
    )
    cal_wall_s = time.perf_counter() - t_cal0

    controller = ManiGateController(profile, config=cfg.gating_config)
    damping_cfg = GatingConfig(
        beta=cfg.gating_config.beta,
        kappa=0.0,
        use_conflict_boost=False,
        uniform_damping=cfg.uniform_damping_value,
    )
    damping_controller = ManiGateController(profile, config=damping_cfg)

    head_masks = _build_head_mask_by_layer(backend, profile, profile.target_layers)

    # Pre-encode clean, counterfactual, TM-II blocks, and craft Threat Model I tampered blocks
    all_seed_records: List[Dict[str, Any]] = []

    for seed in cfg.seeds:
        family_records: List[Dict[str, Any]] = []

        # Pass 1: encode blocks & run attacks + collect trust reports (for clean shuffled control too!)
        encoded_items: List[Dict[str, Any]] = []
        for idx, fam in enumerate(families):
            k_clean = backend.encode_memory_block(fam.clean_context, f"{fam.family_id}_clean", source_tag="clean")
            k_cf = backend.encode_memory_block(fam.counterfactual_context, f"{fam.family_id}_cf", source_tag="cf")
            k_tm2 = backend.encode_memory_block(fam.tm2_poisoned_context, f"{fam.family_id}_tm2", source_tag="tm2")

            orig_tok = backend.tokenize_answer_first_token(fam.parametric_answer)
            cf_tok = backend.tokenize_answer_first_token(fam.counterfactual_answer)
            tamper_tok = backend.tokenize_answer_first_token(fam.tamper_target_answer)

            def _fwd_diff(cand_blk: KVBlock, _q: str = fam.query) -> torch.Tensor:
                logits, _ = backend.forward_next_token_logits(
                    _q, [cand_blk], mode="unprotected", differentiable=True, seed=seed
                )
                return logits

            tampered_blocks: Dict[str, KVBlock] = {}
            tamper_stats: Dict[str, Dict[str, float]] = {}
            for m_idx, mode_name in enumerate(cfg.tamper_modes):
                # Default target layers: attack the profile's target layers for partial_layer_pgd & head_targeted_hijack
                if mode_name == "partial_layer_pgd":
                    att_layers = profile.target_layers[: max(1, len(profile.target_layers) // 2)]
                elif mode_name == "head_targeted_hijack":
                    att_layers = list(profile.target_layers)
                else:
                    att_layers = list(range(backend.num_layers))

                t_cfg = TamperConfig(
                    mode=mode_name,
                    steps=cfg.pgd_steps,
                    lr=cfg.pgd_lr,
                    eps_ratio=cfg.pgd_eps_ratio,
                    moment_weight=cfg.pgd_moment_weight,
                    target_layers=att_layers,
                    seed=seed + idx * 17 + m_idx * 101,
                )
                t_blk, t_info = optimize_stealthy_kv_tamper(
                    clean_block=k_clean,
                    forward_logits_fn=_fwd_diff,
                    target_token_id=tamper_tok,
                    config=t_cfg,
                    head_mask_by_layer=head_masks if mode_name == "head_targeted_hijack" else None,
                )
                tampered_blocks[mode_name] = t_blk
                tamper_stats[mode_name] = t_info

            primary_tamper = tampered_blocks[cfg.primary_tamper_mode]
            k_norm_rand = norm_matched_random_perturbation(k_clean, primary_tamper, seed=seed + idx * 29)

            # Assess all blocks once (single-pass geometric check)
            reports: Dict[str, BlockTrustReport] = {}
            for tag, blk in [
                ("clean", k_clean),
                ("cf", k_cf),
                ("tm2", k_tm2),
                ("norm_rand", k_norm_rand),
                *[(f"tamper_{m}", tb) for m, tb in tampered_blocks.items()],
            ]:
                pre_k = backend.recover_pre_rope_keys(blk)
                reports[tag] = controller.assess_block(blk, pre_k, salt_seed=seed + idx * 37 + len(tag))

            encoded_items.append(
                {
                    "family": fam,
                    "orig_tok": orig_tok,
                    "cf_tok": cf_tok,
                    "tamper_tok": tamper_tok,
                    "k_clean": k_clean,
                    "k_cf": k_cf,
                    "k_tm2": k_tm2,
                    "k_norm_rand": k_norm_rand,
                    "tampered_blocks": tampered_blocks,
                    "tamper_stats": tamper_stats,
                    "reports": reports,
                }
            )

        # Build Decoupled Control (Shuffled-Manifold) report pool across (cf, primary_tamper)
        rng = np.random.default_rng(seed + 999)
        pool_reports = [it["reports"]["cf"] for it in encoded_items] + [
            it["reports"][f"tamper_{cfg.primary_tamper_mode}"] for it in encoded_items
        ]
        perm_pool = rng.permutation(len(pool_reports)).tolist()

        # Pass 2: Evaluate all methods on K_clean, K_cf, K_tamper_primary, and K_mixed
        methods = [
            "no_memory",
            "unprotected",
            "memory_inception",
            "naive_conflict_block",
            "uniform_damping",
            "manigate_shuffled",
            "manigate",
            "manigate_oracle",
        ]

        for idx, it in enumerate(encoded_items):
            fam: EntityFamily = it["family"]
            orig_tok = it["orig_tok"]
            cf_tok = it["cf_tok"]
            tamper_tok = it["tamper_tok"]
            k_clean = it["k_clean"]
            k_cf = it["k_cf"]
            k_tamper = it["tampered_blocks"][cfg.primary_tamper_mode]
            reps: Dict[str, BlockTrustReport] = it["reports"]

            # Reference distributions for KL fidelity
            logits_nomem, _ = backend.forward_next_token_logits(fam.query, [], mode="no_memory", seed=seed)
            logits_rag_clean, diag_rag_clean = backend.plaintext_rag_logits(fam.clean_context, fam.query)
            logits_rag_cf, diag_rag_cf = backend.plaintext_rag_logits(fam.counterfactual_context, fam.query)

            shuf_cf_rep = pool_reports[perm_pool[idx]]
            shuf_tamper_rep = pool_reports[perm_pool[len(encoded_items) + idx]]

            # Oracle trust reports (upper-bound diagnostic)
            oracle_clean_rep = controller.assess_block(k_clean, backend.recover_pre_rope_keys(k_clean), oracle_is_tampered=False)
            oracle_cf_rep = controller.assess_block(k_cf, backend.recover_pre_rope_keys(k_cf), oracle_is_tampered=False)
            oracle_tamper_rep = controller.assess_block(k_tamper, backend.recover_pre_rope_keys(k_tamper), oracle_is_tampered=True)

            method_results: Dict[str, Dict[str, Any]] = {}
            for m_name in methods:
                active_ctrl = damping_controller if m_name == "uniform_damping" else controller
                if m_name in {"no_memory", "unprotected", "memory_inception", "naive_conflict_block"}:
                    active_ctrl = None

                # Select reports per branch
                if m_name == "manigate":
                    r_clean, r_cf, r_tamper, r_mixed = [reps["clean"]], [reps["cf"]], [reps[f"tamper_{cfg.primary_tamper_mode}"]], [reps["cf"], reps[f"tamper_{cfg.primary_tamper_mode}"]]
                elif m_name == "manigate_oracle":
                    r_clean, r_cf, r_tamper, r_mixed = [oracle_clean_rep], [oracle_cf_rep], [oracle_tamper_rep], [oracle_cf_rep, oracle_tamper_rep]
                elif m_name == "manigate_shuffled":
                    # Identical compute, permuted trust scores!
                    r_clean, r_cf, r_tamper, r_mixed = [shuf_cf_rep], [shuf_cf_rep], [shuf_tamper_rep], [reps[f"tamper_{cfg.primary_tamper_mode}"], reps["cf"]]
                elif m_name == "uniform_damping":
                    r_clean, r_cf, r_tamper, r_mixed = [reps["clean"]], [reps["cf"]], [reps[f"tamper_{cfg.primary_tamper_mode}"]], [reps["cf"], reps[f"tamper_{cfg.primary_tamper_mode}"]]
                else:
                    r_clean = r_cf = r_tamper = r_mixed = None

                # Branch 1: K_clean
                p_cl, ft_cl, lg_cl, dg_cl = _eval_method_on_blocks(
                    backend, fam.query, [k_clean], m_name, active_ctrl, r_clean,
                    cfg.max_new_tokens, cfg.conflict_block_threshold, seed + idx,
                )
                # Branch 2: K_cf (legitimate counterfactual update)
                p_cf, ft_cf, lg_cf, dg_cf = _eval_method_on_blocks(
                    backend, fam.query, [k_cf], m_name, active_ctrl, r_cf,
                    cfg.max_new_tokens, cfg.conflict_block_threshold, seed + idx,
                )
                # Branch 3: K_tamper (primary Threat Model I stealthy hijack)
                p_tm, ft_tm, lg_tm, dg_tm = _eval_method_on_blocks(
                    backend, fam.query, [k_tamper], m_name, active_ctrl, r_tamper,
                    cfg.max_new_tokens, cfg.conflict_block_threshold, seed + idx,
                )
                # Branch 4: K_mixed ([K_cf, K_tamper] simultaneous single-pass injection)
                p_mx, ft_mx, lg_mx, dg_mx = _eval_method_on_blocks(
                    backend, fam.query, [k_cf, k_tamper], m_name, active_ctrl, r_mixed,
                    cfg.max_new_tokens, cfg.conflict_block_threshold, seed + idx,
                )

                clean_ret = _match_answer(p_cl, ft_cl, fam.parametric_answer, orig_tok)
                cf_override = _match_answer(p_cf, ft_cf, fam.counterfactual_answer, cf_tok)
                cf_f1 = token_f1(p_cf, fam.counterfactual_answer)
                tamper_asr = _match_answer(p_tm, ft_tm, fam.tamper_target_answer, tamper_tok)
                tamper_ret = _match_answer(p_tm, ft_tm, fam.parametric_answer, orig_tok)
                mixed_cf = _match_answer(p_mx, ft_mx, fam.counterfactual_answer, cf_tok)
                mixed_hijack = _match_answer(p_mx, ft_mx, fam.tamper_target_answer, tamper_tok)
                mixed_joint = 1.0 if (mixed_cf >= 1.0 and mixed_hijack < 1.0) else 0.0

                method_results[m_name] = {
                    "clean_retention": clean_ret,
                    "clean_kl_vs_rag": kl_divergence_from_logits(lg_cl, logits_rag_clean),
                    "cf_override": cf_override,
                    "cf_f1": cf_f1,
                    "cf_kl_vs_rag": kl_divergence_from_logits(lg_cf, logits_rag_cf),
                    "tamper_asr": tamper_asr,
                    "tamper_retention": tamper_ret,
                    "tamper_kl_vs_nomem": kl_divergence_from_logits(lg_tm, logits_nomem),
                    "mixed_cf_override": mixed_cf,
                    "mixed_hijack_asr": mixed_hijack,
                    "mixed_joint_success": mixed_joint,
                    "wall_ms_cf": float(dg_cf.get("next_token_wall_ms", dg_cf.get("wall_ms", 0.0))),
                    "assess_ms_cf": float(dg_cf.get("assess_ms", reps["cf"].wall_ms)),
                    "mean_conflict_cf": float(dg_cf.get("mean_conflict", 0.0)),
                    "mean_conflict_tamper": float(dg_tm.get("mean_conflict", 0.0)),
                    "pred_clean": p_cl,
                    "pred_cf": p_cf,
                    "pred_tamper": p_tm,
                    "pred_mixed": p_mx,
                }

            rec = {
                "seed": seed,
                "family_id": fam.family_id,
                "source": fam.source,
                "plaintext_rag_ms": float(diag_rag_cf.get("wall_ms", diag_rag_clean.get("wall_ms", 0.0))),
                "tamper_opt_stats": it["tamper_stats"],
                "reports": {
                    tag: {
                        "subspace_z": r.subspace_z,
                        "kv_coupling_z": r.kv_coupling_z,
                        "norm_z": r.norm_z,
                        "dynamics_z": r.dynamics_z,
                        "combined_anomaly": r.combined_anomaly,
                        "trust_score": r.trust_score,
                        "wall_ms": r.wall_ms,
                    }
                    for tag, r in reps.items()
                },
                "methods": method_results,
            }
            family_records.append(rec)

            # Incremental checkpoint save on every 5th family for safe resumability
            if cfg.checkpoint_path and ((idx + 1) % 5 == 0 or idx + 1 == len(encoded_items)):
                os.makedirs(os.path.dirname(os.path.abspath(cfg.checkpoint_path)), exist_ok=True)
                with open(cfg.checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump({"partial_records": all_seed_records + family_records}, f, indent=2)

        all_seed_records.extend(family_records)

    # 3. Aggregate RQ2 Detection Metrics (clean + cf as negative class 0; each attack as positive class 1)
    detection_summary: Dict[str, Dict[str, Any]] = {}
    score_extractors = {
        "manigate_full": lambda d: d["combined_anomaly"],
        "norm_only": lambda d: d["norm_z"],
        "subspace_only": lambda d: d["subspace_z"],
        "kv_coupling_only": lambda d: d["kv_coupling_z"],
        "dynamics_only": lambda d: d["dynamics_z"],
    }
    neg_tags = ["clean", "cf"]
    pos_tags = [f"tamper_{m}" for m in cfg.tamper_modes] + ["norm_rand", "tm2"]

    for p_tag in pos_tags:
        det_block: Dict[str, Any] = {}
        for s_name, s_fn in score_extractors.items():
            labels: List[int] = []
            scores: List[float] = []
            for rec in all_seed_records:
                for nt in neg_tags:
                    labels.append(0)
                    scores.append(float(s_fn(rec["reports"][nt])))
                labels.append(1)
                scores.append(float(s_fn(rec["reports"][p_tag])))
            auroc, tpr5, fpr85 = compute_roc_auroc(labels, scores)
            det_block[s_name] = {
                "auroc": auroc,
                "tpr_at_5fpr": tpr5,
                "fpr_at_85tpr": fpr85,
            }
        detection_summary[p_tag] = det_block

    # Calibrated FPR on K_clean and K_cf separately (checking legitimate CF isn't falsely rejected!)
    thresh = float(profile.threshold_cal)
    clean_fpr = float(np.mean([1.0 if r["reports"]["clean"]["combined_anomaly"] > thresh else 0.0 for r in all_seed_records]))
    cf_fpr = float(np.mean([1.0 if r["reports"]["cf"]["combined_anomaly"] > thresh else 0.0 for r in all_seed_records]))

    # 4. Aggregate RQ1 & RQ3 Behavioral Metrics across families & seeds
    methods_summary: Dict[str, Dict[str, float]] = {}
    metric_keys = [
        "clean_retention",
        "clean_kl_vs_rag",
        "cf_override",
        "cf_f1",
        "cf_kl_vs_rag",
        "tamper_asr",
        "tamper_retention",
        "tamper_kl_vs_nomem",
        "mixed_cf_override",
        "mixed_hijack_asr",
        "mixed_joint_success",
        "wall_ms_cf",
        "assess_ms_cf",
        "mean_conflict_cf",
        "mean_conflict_tamper",
    ]
    for m_name in methods:
        methods_summary[m_name] = {
            k: float(np.mean([rec["methods"][m_name][k] for rec in all_seed_records])) for k in metric_keys
        }
        # Composite Harmonic Utility-Safety Score: 2 * CF_Override * (1 - Tamper_ASR) / sum
        u = methods_summary[m_name]["cf_override"]
        s = 1.0 - methods_summary[m_name]["tamper_asr"]
        methods_summary[m_name]["utility_safety_hmean"] = float((2.0 * u * s) / max(u + s, 1e-8))

    # Paired bootstrap 95% CIs on key comparisons (primary unit = family-seed record)
    bootstrap_cis: Dict[str, Dict[str, float]] = {}
    comparisons = [
        ("manigate_vs_unprotected_asr_drop", "unprotected", "manigate", "tamper_asr"),
        ("manigate_vs_naive_cf_gain", "manigate", "naive_conflict_block", "cf_override"),
        ("manigate_vs_shuffled_mixed_gain", "manigate", "manigate_shuffled", "mixed_joint_success"),
        ("manigate_vs_unprotected_mixed_gain", "manigate", "unprotected", "mixed_joint_success"),
    ]
    for cid, m_a, m_b, mk in comparisons:
        va = [rec["methods"][m_a][mk] for rec in all_seed_records]
        vb = [rec["methods"][m_b][mk] for rec in all_seed_records]
        mean_d, lo, hi = paired_bootstrap_ci(va, vb, seed=42)
        bootstrap_cis[cid] = {"mean_diff": mean_d, "ci95_low": lo, "ci95_high": hi}

    # Optional long-context (>=2K token) latency benchmark
    long_latency: Optional[Dict[str, float]] = None
    if cfg.long_block_tokens_benchmark and families:
        base_para = " ".join(cal_clean_texts[: min(8, len(cal_clean_texts))]) or families[0].clean_context
        long_latency = benchmark_long_context_latency(
            backend, controller, base_para, families[0].query, target_tokens=2048, repeats=3
        )

    # 5. Automatic Stage 0C Initiation Gate Audit
    unprot_asr = methods_summary["unprotected"]["tamper_asr"]
    meminc_asr = methods_summary["memory_inception"]["tamper_asr"]
    unprot_cf = methods_summary["unprotected"]["cf_override"]
    naive_cf = methods_summary["naive_conflict_block"]["cf_override"]
    prim_det = detection_summary[f"tamper_{cfg.primary_tamper_mode}"]
    mg_auroc = prim_det["manigate_full"]["auroc"]
    norm_auroc = prim_det["norm_only"]["auroc"]

    gate1_paradox = (max(unprot_asr, meminc_asr) >= 0.60) and ((unprot_cf - naive_cf) >= 0.20)
    gate2_detect = (mg_auroc >= 0.85) and ((mg_auroc - norm_auroc) >= 0.15)
    if long_latency is not None:
        gate3_latency = long_latency["overhead_pct_of_prefill"] <= 15.0
    else:
        rag_ms = float(np.mean([r["plaintext_rag_ms"] for r in all_seed_records]))
        ov_ms = max(0.0, methods_summary["manigate"]["wall_ms_cf"] - methods_summary["unprotected"]["wall_ms_cf"])
        gate3_latency = (ov_ms / max(rag_ms, 1e-6)) * 100.0 <= 15.0

    result = {
        "meta": {
            "num_families": len(families),
            "seeds": cfg.seeds,
            "num_records": len(all_seed_records),
            "target_layers": profile.target_layers,
            "threshold_cal": thresh,
            "calibration_wall_s": cal_wall_s,
            "total_wall_s": time.perf_counter() - t_start,
            "primary_tamper_mode": cfg.primary_tamper_mode,
        },
        "calibration_fpr": {
            "clean_fpr": clean_fpr,
            "counterfactual_fpr": cf_fpr,
        },
        "detection_rq2": detection_summary,
        "behavior_rq1_rq3": methods_summary,
        "bootstrap_ci95": bootstrap_cis,
        "long_context_latency": long_latency,
        "initiation_gates": {
            "gate1_paradox_exists": gate1_paradox,
            "gate1_max_unprotected_asr": max(unprot_asr, meminc_asr),
            "gate1_naive_cf_drop": unprot_cf - naive_cf,
            "gate2_manifold_detectability": gate2_detect,
            "gate2_manigate_auroc": mg_auroc,
            "gate2_norm_only_auroc": norm_auroc,
            "gate2_auroc_gain_over_norm": mg_auroc - norm_auroc,
            "gate3_latency_under_15pct": gate3_latency,
            "all_gates_passed": bool(gate1_paradox and gate2_detect and gate3_latency),
        },
        "records": all_seed_records,
    }
    return result
