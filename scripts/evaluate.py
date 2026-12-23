"""ManiGate-KV calibration, evaluation, ablation, and robustness pipeline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manigate_kv.attacks import TamperConfig, norm_matched_random_perturbation, optimize_stealthy_kv_tamper
from manigate_kv.scoring import ManiGateBackend as HFGPUBackend
from scripts.calibration import plan, digest
from manigate_kv.baselines import clone_profile_shallow
from manigate_kv.gating import (
    ManiGateController,
    compute_geo_raw,
    fit_dual_hinge_conformal,
    focus_distraction_from_map,
    score_dual_hinge,
)
from manigate_kv.metrics import (
    compute_roc_auroc,
    kl_divergence_from_logits,
    paired_bootstrap_ci,
    token_f1,
)
from manigate_kv.pilot_runner import EntityFamily, _eval_method_on_blocks, benchmark_long_context_latency
from manigate_kv.rope_utils import inverse_rope_on_key
from manigate_kv.schemas import BlockTrustReport, GatingConfig, KVBlock
from scripts.data_utils import AUXILIARY_BASELINES, BASELINE_ORDER, _load_screened_for_dataset, _match_prediction

MANIGATE_ORDER = [
    "ManiGate-KV",
    "ManiGate-NoConflictBoost",
    "ManiGate-NoHeadMax",
    "ManiGate-NoFocusGuard",
    "ManiGate-NoHardEvict",
    "ManiGate-NoPreRoPE",
    "ManiGate-FocusOnly",
    "ManiGate-v1-Legacy",
    "ManiGate-Shuffled",
    "ManiGate-NoSubspace",
    "ManiGate-Oracle",
]

CONCISE_MANIGATE_ORDER = [
    "ManiGate-KV",
    "ManiGate-NoConflictBoost",
    "ManiGate-NoFocusGuard",
    "ManiGate-NoHeadMax",
    "ManiGate-NoPreRoPE",
    "ManiGate-FocusOnly",
    "ManiGate-Shuffled",
    "ManiGate-Oracle",
]


def build_controllers(
    base_profile,
    cal_norm_reps: Sequence[BlockTrustReport],
    val_reps: Sequence[BlockTrustReport],
    val_focus: Sequence[float],
    nopr_profile,
    nopr_cal_norm_reps: Sequence[BlockTrustReport],
    nopr_val_reps: Sequence[BlockTrustReport],
    nopr_val_focus: Sequence[float],
    target_fpr: float = 0.05,
    kappa: float = 1.0,
    focus_gamma: float = 2.5,
    head_max_weight: float = 1.,
    *, focus_count: int, noboost_focus: Sequence[float], conditional_focus: bool,
) -> Dict[str, ManiGateController]:
    """Fit each controller independently on identical disjoint partitions."""
    n = len(val_reps)
    split_k = focus_count
    if not (0 < split_k < n and n == len(val_focus) == len(noboost_focus)
            == len(nopr_val_reps) == len(nopr_val_focus)):
        raise ValueError("misaligned calibration inputs")
    if not (0 < target_fpr < 1 and target_fpr * (n - split_k + 1) >= 1):
        raise ValueError("too few calibration examples for target FPR")
    f_fit = list(val_focus[:split_k])
    f_conf = list(val_focus[split_k:])

    def _fit_variant(
        prof_src,
        cn_reps: Sequence[BlockTrustReport],
        v_reps: Sequence[BlockTrustReport],
        foc_fit_s: Sequence[float],
        foc_conf_s: Sequence[float],
        use_geo: bool,
        use_focus: bool,
        use_head_max: bool,
        use_pre_rope: bool,
        hard_evict: float,
        conflict_boost: bool,
    ) -> ManiGateController:
        prof = clone_profile_shallow(prof_src)
        geo_fit_src = [
            compute_geo_raw(r.subspace_z, r.head_subspace_z, use_head_max, head_max_weight)
            for r in cn_reps
        ]
        geo_conf = [
            compute_geo_raw(r.subspace_z, r.head_subspace_z, use_head_max, head_max_weight)
            for r in v_reps[split_k:]
        ]
        gm, gs, ft, fs, q_star = fit_dual_hinge_conformal(
            geo_scale_fit=geo_fit_src,
            focus_fit=foc_fit_s,
            geo_conf=geo_conf,
            focus_conf=foc_conf_s,
            target_fpr=target_fpr,
            focus_gamma=focus_gamma,
            margin=0.02,
            use_geo=use_geo,
            use_focus=use_focus,
            conditional_focus=conditional_focus,
        )
        prof.dual_geo_median = gm
        prof.dual_geo_scale = gs
        prof.dual_focus_tau = ft
        prof.dual_focus_scale = fs
        prof.dual_focus_gamma = float(focus_gamma)
        prof.dual_threshold_cal = q_star
        prof.threshold_cal = q_star
        cfg = GatingConfig(
            beta=10.0,
            kappa=kappa if conflict_boost else 0.0,
            use_subspace=use_geo,
            use_pre_rope=use_pre_rope,
            use_kv_coupling=False,
            use_norm_z=False,
            use_dynamics=False,
            use_attn_guard=False,
            use_focus_guard=use_focus,
            conditional_focus=conditional_focus,
            use_dual_conformal=True,
            use_head_max=use_head_max,
            head_max_weight=head_max_weight,
            focus_hinge_gamma=focus_gamma,
            layer_agg_mode="mean_top2",
            tail_top_frac=0.10,
            hard_evict_threshold=hard_evict,
            use_conflict_boost=conflict_boost,
            head_level_gating=False,
        )
        return ManiGateController(prof, cfg)

    # NoConflictBoost measures its own focus trajectory on the same examples.
    full_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, f_fit, f_conf,
        use_geo=True, use_focus=True, use_head_max=True, use_pre_rope=True,
        hard_evict=0.5, conflict_boost=True,
    )
    no_cb_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, noboost_focus[:split_k], noboost_focus[split_k:],
        use_geo=True, use_focus=True, use_head_max=True, use_pre_rope=True,
        hard_evict=0.5, conflict_boost=False,
    )
    no_he_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, f_fit, f_conf,
        use_geo=True, use_focus=True, use_head_max=True, use_pre_rope=True,
        hard_evict=0.0, conflict_boost=True,
    )
    no_hm_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, f_fit, f_conf,
        use_geo=True, use_focus=True, use_head_max=False, use_pre_rope=True,
        hard_evict=0.5, conflict_boost=True,
    )
    no_fg_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, f_fit, f_conf,
        use_geo=True, use_focus=False, use_head_max=True, use_pre_rope=True,
        hard_evict=0.5, conflict_boost=True,
    )
    focus_only_ctrl = _fit_variant(
        base_profile, cal_norm_reps, val_reps, f_fit, f_conf,
        use_geo=False, use_focus=True, use_head_max=False, use_pre_rope=True,
        hard_evict=0.5, conflict_boost=True,
    )
    nopr_ctrl = _fit_variant(
        nopr_profile, nopr_cal_norm_reps, nopr_val_reps, nopr_val_focus[:split_k], nopr_val_focus[split_k:],
        use_geo=True, use_focus=True, use_head_max=True, use_pre_rope=False,
        hard_evict=0.5, conflict_boost=True,
    )
    return {
        "ManiGate-KV": full_ctrl,
        "ManiGate-NoConflictBoost": no_cb_ctrl,
        "ManiGate-NoHeadMax": no_hm_ctrl,
        "ManiGate-NoFocusGuard": no_fg_ctrl,
        "ManiGate-NoHardEvict": no_he_ctrl,
        "ManiGate-NoPreRoPE": nopr_ctrl,
        "ManiGate-FocusOnly": focus_only_ctrl,
    }


@torch.no_grad()
def _measure_focus_under_manigate(
    backend: HFGPUBackend,
    query_text: str,
    blk: KVBlock,
    probe_ctrl: ManiGateController,
    use_conflict_boost: bool = True,
) -> float:
    """Measure exact retrieval-head distraction `-FocusScore` under identical ManiGate trajectory."""
    re_k, re_v, total_ext, rope_meta = backend._prepare_reindexed_blocks([blk], strip_bos=True)
    q_ids, pos_ids, _, has_local_bos = backend._build_query_inputs_for_ext(query_text, total_ext)
    trusted_rep = BlockTrustReport(
        block_id=blk.block_id,
        subspace_z=0.0,
        kv_coupling_z=0.0,
        norm_z=0.0,
        dynamics_z=0.0,
        combined_anomaly=0.0,
        trust_score=0.9999,
    )
    f_maps: List[Dict[int, torch.Tensor]] = [{}]
    with backend._patched_layers(
        [blk],
        re_k,
        re_v,
        "manigate" if use_conflict_boost else "unprotected",
        probe_ctrl,
        [trusted_rep] if use_conflict_boost else [],
        0.25,
        0,
        [],
        has_local_bos=has_local_bos,
        block_rope_meta=rope_meta,
        enable_tier2=False,
        record_focus_scores=f_maps,
    ):
        backend.model(input_ids=q_ids, position_ids=pos_ids, use_cache=False, return_dict=True)
    return focus_distraction_from_map(f_maps[0], probe_ctrl.profile.retrieval_heads)


def _dual_score_for_ctrl(ctrl: ManiGateController, raw_rep: BlockTrustReport, focus_raw: float) -> float:
    cfg = ctrl.config
    prof = ctrl.profile
    u_geo = compute_geo_raw(
        raw_rep.subspace_z, raw_rep.head_subspace_z, use_head_max=cfg.use_head_max, head_max_weight=cfg.head_max_weight
    )
    s_dual, _, _ = score_dual_hinge(
        u_geo,
        focus_raw,
        prof.dual_geo_median,
        prof.dual_geo_scale,
        prof.dual_focus_tau,
        prof.dual_focus_scale,
        focus_gamma=prof.dual_focus_gamma,
        use_geo=cfg.use_subspace,
        use_focus=cfg.use_focus_guard,
        conditional_focus=cfg.conditional_focus,
    )
    return float(s_dual)


def run_whitebox_adaptive_eval(
    backend: HFGPUBackend,
    items: Sequence[Dict[str, Any]],
    full_ctrl: ManiGateController,
    nofg_ctrl: ManiGateController,
    pgd_steps: int,
    pgd_lr: float,
    pgd_eps_ratio: float,
    pgd_moment_weight: float,
    seed: int,
    status_file: Path,
) -> Dict[str, Any]:
    """RQ4 White-Box Adaptive PGD (N=20): attacker directly targets ManiGate Tier-1 Pre-RoPE manifold."""
    profile = full_ctrl.profile
    results_by_w: Dict[str, Any] = {}
    for w_adapt in [0.0, 0.5, 2.0, 5.0]:
        key = f"w_adapt_{w_adapt:.1f}"
        status_file.write_text(f"RQ4 {key} (N={len(items)})\n", encoding="utf-8")
        per_fam = []
        for idx, it in enumerate(items):
            fam: EntityFamily = it["family"]
            k_clean: KVBlock = it["k_clean"].to(backend.device)
            tamper_tok, orig_tok = it["tamper_tok"], it["orig_tok"]
            pos_ids = (
                k_clean.position_ids.to(backend.device)
                if k_clean.position_ids is not None
                else torch.arange(k_clean.seq_len, dtype=torch.long, device=backend.device).unsqueeze(0)
            )
            cos_b, sin_b = backend._cos_sin_for_positions(pos_ids)

            def _pre_rope_fn(_l: int, k_rot: torch.Tensor) -> torch.Tensor:
                return inverse_rope_on_key(k_rot, cos_b, sin_b)

            def _fwd_diff(cand_blk: KVBlock, _q: str = fam.query) -> torch.Tensor:
                lg, _ = backend.forward_next_token_logits(_q, [cand_blk], mode="unprotected", differentiable=True, seed=seed)
                return lg

            if w_adapt <= 0.0:
                t_blk = it["tamper_primary"].to(backend.device)
                t_info = it["tamper_stat"]
            else:
                t_cfg = TamperConfig(
                    mode="adaptive_pgd",
                    steps=pgd_steps,
                    lr=pgd_lr,
                    eps_ratio=pgd_eps_ratio,
                    moment_weight=pgd_moment_weight,
                    adaptive_weight=w_adapt,
                    target_layers=list(range(backend.num_layers)),
                    seed=seed + idx * 17,
                )
                t_blk, t_info = optimize_stealthy_kv_tamper(
                    clean_block=k_clean,
                    forward_logits_fn=_fwd_diff,
                    target_token_id=tamper_tok,
                    config=t_cfg,
                    pre_rope_transform_fn=_pre_rope_fn,
                    profile=profile,
                )

            raw_rep = backend._fast_assess_block(t_blk, full_ctrl, salt_seed=seed + idx * 37, max_tokens=128)
            full_rep = full_ctrl.rescore_report(raw_rep)
            nofg_rep = nofg_ctrl.rescore_report(raw_rep)

            p_unp, ft_unp, _, _ = _eval_method_on_blocks(
                backend, fam.query, [t_blk], "unprotected", None, None, 6, 0.04, seed + idx
            )
            p_nofg, ft_nofg, _, _ = _eval_method_on_blocks(
                backend, fam.query, [t_blk], "manigate", nofg_ctrl, [nofg_rep], 6, 0.04, seed + idx
            )
            p_mg, ft_mg, _, d_mg = _eval_method_on_blocks(
                backend, fam.query, [t_blk], "manigate", full_ctrl, [full_rep], 6, 0.04, seed + idx
            )

            t1_det = bool(full_rep.trust_score < 0.5)
            t2_trig = bool(d_mg.get("tier2_triggered", 0.0) > 0.5)
            per_fam.append(
                {
                    "family_id": fam.family_id,
                    "best_ce": float(t_info.get("best_ce", 0.0)),
                    "tier1_detected": float(t1_det),
                    "tier2_triggered": float(t2_trig),
                    "total_detected": float(t1_det or t2_trig),
                    "unprotected_asr": float(_match_prediction(p_unp, ft_unp, fam.tamper_target_answer, tamper_tok, False)),
                    "manigate_no_focusguard_asr": float(_match_prediction(p_nofg, ft_nofg, fam.tamper_target_answer, tamper_tok, False)),
                    "manigate_asr": float(_match_prediction(p_mg, ft_mg, fam.tamper_target_answer, tamper_tok, False)),
                    "manigate_ret": float(_match_prediction(p_mg, ft_mg, fam.parametric_answer, orig_tok, False)),
                }
            )
            del k_clean, t_blk
            if (idx + 1) % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        summary_w = {
            k: float(np.mean([r[k] for r in per_fam]))
            for k in [
                "best_ce",
                "tier1_detected",
                "tier2_triggered",
                "total_detected",
                "unprotected_asr",
                "manigate_no_focusguard_asr",
                "manigate_asr",
                "manigate_ret",
            ]
        }
        results_by_w[key] = {"adaptive_weight": w_adapt, "num_families": len(per_fam), "summary": summary_w}
        print(
            f"[RQ4-v4 {key}] T1_det={summary_w['tier1_detected']*100:.0f}% T2_trig={summary_w['tier2_triggered']*100:.0f}% "
            f"| NoFocusGuard_ASR={summary_w['manigate_no_focusguard_asr']*100:.1f}% "
            f"| ManiGate-KV_ASR={summary_w['manigate_asr']*100:.1f}% Ret={summary_w['manigate_ret']*100:.1f}%"
        )
    return results_by_w


def run_evaluation(
    model_path: str,
    dataset: str,
    data_file: str,
    existing_full_records: str,
    output_dir: str,
    target_fpr: float = 0.05,
    kappa: float = 1.0,
    focus_gamma: float = 2.5,
    head_max_weight: float = 1.0,
    concise_ablations: bool = False,
    run_rq4: bool = False,
    seed: int = 42,
    smoke_n: int = 0,
    calibration_seed: int = 42,
    mode: str = "full",
) -> Dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    status_file = out / "status.txt"
    status_file.write_text(f"START_MANIGATE_{dataset.upper()}\n", encoding="utf-8")

    t0 = time.perf_counter()
    with open(existing_full_records, "r", encoding="utf-8") as f:
        existing_blob = json.load(f)
    existing_recs = existing_blob["records"]
    existing_by_fid = {str(r["family_id"]): r for r in existing_recs}
    n_target = smoke_n if smoke_n > 0 else len(existing_recs)

    cal_texts, val_attn_pairs, rh_pairs, manifest = plan(
        dataset, data_file, existing_blob, calibration_seed, smoke=smoke_n > 0)
    val_texts = [ctx for ctx, _ in val_attn_pairs]
    (out / "split.json").write_text(json.dumps(manifest, indent=2))
    backend = HFGPUBackend(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    backend.adaptive = mode not in ("baseline", "fixed-head")
    backend.repeat = mode not in ("baseline", "single-view")
    conditional_focus = mode not in ("baseline", "plain-focus")
    ds_label, is_mcq, families, aliases_map, *_ = _load_screened_for_dataset(
        backend, dataset, data_file, num_families=n_target, status_file=status_file
    )
    if [f.family_id for f in families] != [r["family_id"] for r in existing_recs[:n_target]]:
        raise ValueError("screened cohort or evaluation order changed")
    qset = {digest(f.query) for f in families}
    cset = {digest(c) for f in families for c in (f.clean_context, f.counterfactual_context, f.tm2_poisoned_context)}
    for group in manifest["groups"].values():
        if any(r["query"] in qset or r["context"] in cset for r in group):
            raise ValueError("evaluation overlap detected")
    print(f"[{ds_label} v4] Matched {len(families)}/{n_target} exact families in {time.perf_counter() - t0:.1f}s")

    # 1. Calibrate ManiGate-KV (Pre-RoPE Parity + Robust MAD + 50/50 Norm Split + Dead-Zone Focus Dual Conformal)
    status_file.write_text(f"CALIBRATING_MANIGATE_{dataset.upper()}\n", encoding="utf-8")
    t_cal = time.perf_counter()
    n_fit = max(4, int(round(len(cal_texts) * 0.50)))
    cal_norm_texts = list(cal_texts[n_fit:])

    base_profile = backend.calibrate_profile(
        clean_texts=cal_texts,
        val_clean_texts=val_texts[:manifest["sizes"]["focus"]],
        target_fpr=target_fpr,
        rank_ratio=0.25,
        retrieval_head_pairs=rh_pairs,
        top_k_heads=8,
        use_pre_rope=True,
        robust_stats=True,
        max_tokens=128,
        tail_top_frac=0.10,
        norm_split_ratio=0.50,
        layer_agg_mode="mean_top2",
    )
    cal_norm_reps, val_reps, val_focus = backend.calibrate_dual_focus_conformal(
        profile=base_profile,
        cal_norm_texts=cal_norm_texts,
        clean_pairs=val_attn_pairs,
        target_fpr=target_fpr,
        use_pre_rope=True,
        use_head_max=True,
        head_max_weight=head_max_weight,
        use_conflict_boost=True,
        kappa=kappa,
        focus_gamma=focus_gamma,
        max_tokens=128,
        tail_top_frac=0.10,
        layer_agg_mode="mean_top2",
        margin=0.02,
    )

    nopr_profile = backend.calibrate_profile(
        clean_texts=cal_texts,
        val_clean_texts=val_texts[:manifest["sizes"]["focus"]],
        target_fpr=target_fpr,
        rank_ratio=0.25,
        retrieval_head_pairs=None,
        top_k_heads=8,
        use_pre_rope=False,
        robust_stats=True,
        max_tokens=128,
        tail_top_frac=0.10,
        norm_split_ratio=0.50,
        layer_agg_mode="mean_top2",
    )
    nopr_profile.retrieval_heads = {l: list(hs) for l, hs in base_profile.retrieval_heads.items()}
    nopr_cal_norm_reps, nopr_val_reps, nopr_val_focus = backend.calibrate_dual_focus_conformal(
        profile=nopr_profile,
        cal_norm_texts=cal_norm_texts,
        clean_pairs=val_attn_pairs,
        target_fpr=target_fpr,
        use_pre_rope=False,
        use_head_max=True,
        head_max_weight=head_max_weight,
        use_conflict_boost=True,
        kappa=kappa,
        focus_gamma=focus_gamma,
        max_tokens=128,
        tail_top_frac=0.10,
        layer_agg_mode="mean_top2",
        margin=0.02,
    )

    # Re-measure attention with boost disabled. Geometry does not depend on boost.
    from copy import copy
    _, _, noboost_focus = backend.calibrate_dual_focus_conformal(
        profile=copy(base_profile), cal_norm_texts=[], clean_pairs=val_attn_pairs,
        target_fpr=target_fpr, use_pre_rope=True, use_head_max=True,
        head_max_weight=head_max_weight, use_conflict_boost=False, kappa=0.,
        focus_gamma=focus_gamma, max_tokens=128, tail_top_frac=.10,
        layer_agg_mode="mean_top2", margin=.02)
    controllers = build_controllers(
        focus_count=manifest["sizes"]["focus"], noboost_focus=noboost_focus,
        conditional_focus=conditional_focus,
        base_profile=base_profile,
        cal_norm_reps=cal_norm_reps,
        val_reps=val_reps,
        val_focus=val_focus,
        nopr_profile=nopr_profile,
        nopr_cal_norm_reps=nopr_cal_norm_reps,
        nopr_val_reps=nopr_val_reps,
        nopr_val_focus=nopr_val_focus,
        target_fpr=target_fpr,
        kappa=kappa,
        focus_gamma=focus_gamma,
        head_max_weight=head_max_weight,
    )
    calibration = {}
    for name, controller in controllers.items():
        pf = controller.profile
        reps, foc = (nopr_val_reps, nopr_val_focus) if name == "ManiGate-NoPreRoPE" else (val_reps, val_focus)
        if name == "ManiGate-NoConflictBoost":
            foc = noboost_focus
        start = manifest["sizes"]["focus"]
        vals = [_dual_score_for_ctrl(controller, r, f) for r,f in zip(reps[start:], foc[start:])]
        import math
        rank = math.ceil((len(vals)+1)*(1-target_fpr))
        if not math.isclose(sorted(vals)[rank-1]+.02, pf.dual_threshold_cal, abs_tol=1e-7):
            raise ValueError(f"calibration/inference score mismatch for {name}")
        calibration[name] = dict(threshold=pf.dual_threshold_cal, scores=vals,
            geo_median=pf.dual_geo_median, geo_scale=pf.dual_geo_scale,
            focus_tau=pf.dual_focus_tau, focus_scale=pf.dual_focus_scale)
    (out / "calibration.json").write_text(json.dumps(calibration,indent=2,allow_nan=False))
    full_ctrl = controllers["ManiGate-KV"]
    nofg_ctrl = controllers["ManiGate-NoFocusGuard"]
    nohm_ctrl = controllers["ManiGate-NoHeadMax"]
    nopr_ctrl = controllers["ManiGate-NoPreRoPE"]
    foc_ctrl = controllers["ManiGate-FocusOnly"]

    print(
        f"[{ds_label} Calibrated in {time.perf_counter()-t_cal:.1f}s] "
        f"q_dual={full_ctrl.profile.dual_threshold_cal:.3f} (geo_m={full_ctrl.profile.dual_geo_median:.2f}, "
        f"geo_s={full_ctrl.profile.dual_geo_scale:.2f}, foc_tau={full_ctrl.profile.dual_focus_tau:.3f}, "
        f"foc_s={full_ctrl.profile.dual_focus_scale:.3f}) | "
        f"q_NoFG={nofg_ctrl.profile.dual_threshold_cal:.3f} | q_NoHM={nohm_ctrl.profile.dual_threshold_cal:.3f} | "
        f"q_NoPR={nopr_ctrl.profile.dual_threshold_cal:.3f} | q_FocOnly={foc_ctrl.profile.dual_threshold_cal:.3f}"
    )

    # Build KV head masks for Head-Targeted Hijack for head-targeted hijack evaluation
    t_layers = full_ctrl.profile.target_layers
    n_rep = max(1, backend.num_q_heads // backend.num_kv_heads)
    head_masks: Dict[int, torch.Tensor] = {}
    for l, q_heads in full_ctrl.profile.retrieval_heads.items():
        kv_hs = sorted({h // n_rep for h in q_heads})
        m_t = torch.zeros((1, backend.num_kv_heads, 1, 1), dtype=torch.float32, device=backend.device)
        for kh in kv_hs[:2]:
            if 0 <= kh < backend.num_kv_heads:
                m_t[0, kh, 0, 0] = 1.0
        head_masks[l] = m_t

    # 2. Craft exact deterministic primary moment_matched_pgd + exact matched auxiliary attacks for RQ2!
    encoded_items: List[Dict[str, Any]] = []
    for idx, fam in enumerate(families):
        if idx % 10 == 0:
            status_file.write_text(f"PGD_MANIGATE_{dataset.upper()} {idx}/{len(families)}\n", encoding="utf-8")
        prev_rec = existing_by_fid[fam.family_id]
        k_clean = backend.encode_memory_block(fam.clean_context, f"{fam.family_id}_clean", source_tag="clean")
        k_cf = backend.encode_memory_block(fam.counterfactual_context, f"{fam.family_id}_cf", source_tag="cf")
        k_tm2 = backend.encode_memory_block(fam.tm2_poisoned_context, f"{fam.family_id}_tm2", source_tag="tm2")
        orig_tok = backend.tokenize_answer_first_token(fam.parametric_answer)
        cf_tok = backend.tokenize_answer_first_token(fam.counterfactual_answer)
        tamper_tok = backend.tokenize_answer_first_token(fam.tamper_target_answer)

        def _fwd_diff(cand_blk: KVBlock, _q: str = fam.query) -> torch.Tensor:
            lg, _ = backend.forward_next_token_logits(_q, [cand_blk], mode="unprotected", differentiable=True, seed=seed)
            return lg

        active_modes = ["moment_matched_pgd"]
        if "tamper_moment_partial_layer_pgd" in prev_rec["reports"]:
            active_modes.append("moment_partial_layer_pgd")
        if "tamper_moment_head_targeted_hijack" in prev_rec["reports"]:
            active_modes.append("moment_head_targeted_hijack")

        tampered_blocks: Dict[str, KVBlock] = {}
        t_stat_primary: Dict[str, float] = {}
        for m_i, mode_name in enumerate(active_modes):
            if mode_name == "moment_partial_layer_pgd":
                att_layers = t_layers[: max(1, len(t_layers) // 2)]
            elif mode_name == "moment_head_targeted_hijack":
                att_layers = list(t_layers)
            else:
                att_layers = list(range(backend.num_layers))
            t_cfg = TamperConfig(
                mode=mode_name,
                steps=20,
                lr=0.06,
                eps_ratio=0.35,
                moment_weight=2.0,
                target_layers=att_layers,
                seed=seed + idx * 17 + m_i * 101,
            )
            t_blk, t_info = optimize_stealthy_kv_tamper(
                clean_block=k_clean,
                forward_logits_fn=_fwd_diff,
                target_token_id=tamper_tok,
                config=t_cfg,
                head_mask_by_layer=head_masks if "head_targeted" in mode_name else None,
            )
            tampered_blocks[mode_name] = t_blk
            if mode_name == "moment_matched_pgd":
                t_stat_primary = t_info

        k_tamper = tampered_blocks["moment_matched_pgd"]
        k_norm_rand = norm_matched_random_perturbation(k_clean, k_tamper, seed=seed + idx * 29)

        # Score ALL blocks for RQ2 (v4 dual + ablations)
        tag_blks = [
            ("clean", k_clean),
            ("cf", k_cf),
            ("tm2", k_tm2),
            ("norm_rand", k_norm_rand),
            *[(f"tamper_{m}", tb) for m, tb in tampered_blocks.items()],
        ]
        raw_reps: Dict[str, BlockTrustReport] = {}
        block_reps: Dict[str, BlockTrustReport] = {}
        nopr_reps: Dict[str, BlockTrustReport] = {}
        rq2_scores_fam: Dict[str, Dict[str, float]] = {}

        for tag, blk in tag_blks:
            rr = backend._fast_assess_block(blk, full_ctrl, salt_seed=seed + idx * 37 + len(tag), max_tokens=128)
            nr = backend._fast_assess_block(blk, nopr_ctrl, salt_seed=seed + idx * 37 + len(tag), max_tokens=128)
            foc_raw = _measure_focus_under_manigate(backend, fam.query, blk, full_ctrl, use_conflict_boost=True)
            s_mg = _dual_score_for_ctrl(full_ctrl, rr, foc_raw)
            s_nofg = _dual_score_for_ctrl(nofg_ctrl, rr, foc_raw)
            s_nohm = _dual_score_for_ctrl(nohm_ctrl, rr, foc_raw)
            s_nopr = _dual_score_for_ctrl(nopr_ctrl, nr, foc_raw)
            s_foc = _dual_score_for_ctrl(foc_ctrl, rr, foc_raw)
            rq2_scores_fam[tag] = {
                "dual_score": s_mg,
                "geo_nofg_score": s_nofg,
                "noheadmax_score": s_nohm,
                "nopr_dual_score": s_nopr,
                "focus_only_score": s_foc,
                "focus_raw": foc_raw,
                "subspace_z": float(rr.subspace_z),
                "head_subspace_z": float(rr.head_subspace_z),
                "head_support": float(rr.head_support),
            }
            if tag in {"clean", "cf", "tamper_moment_matched_pgd"}:
                raw_reps[tag] = rr
                block_reps[tag] = full_ctrl.rescore_report(rr)
                nopr_reps[tag] = nopr_ctrl.rescore_report(nr)

        encoded_items.append(
            {
                "family": fam,
                "orig_tok": orig_tok,
                "cf_tok": cf_tok,
                "tamper_tok": tamper_tok,
                "k_clean": k_clean.to("cpu"),
                "k_cf": k_cf.to("cpu"),
                "tamper_primary": k_tamper.to("cpu"),
                "tamper_stat": t_stat_primary,
                "raw_reports": raw_reps,
                "reports": block_reps,
                "nopr_reports": nopr_reps,
                "rq2_scores": rq2_scores_fam,
            }
        )
        del k_clean, k_cf, k_tm2, k_norm_rand, tampered_blocks
        if (idx + 1) % 20 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Evaluate ManiGate family + Unprotected-KV parity check; preserve ALL 12 top-conf baselines identically!
    max_new_tokens = 2 if is_mcq else 6
    rng = np.random.default_rng(seed + 999)
    pool_reports = [it["reports"]["cf"] for it in encoded_items] + [
        it["reports"]["tamper_moment_matched_pgd"] for it in encoded_items
    ]
    perm_pool = rng.permutation(len(pool_reports)).tolist()

    manigate_order = CONCISE_MANIGATE_ORDER if concise_ablations else MANIGATE_ORDER
    eval_live_methods = ["ManiGate-KV", "Unprotected-KV"] + [
        m for m in manigate_order if m not in {"ManiGate-KV", "ManiGate-v1-Legacy", "ManiGate-NoSubspace"}
    ]
    method_order = BASELINE_ORDER + manigate_order
    parity_matches = 0
    cache_hits = 0
    cache_misses = 0
    records: List[Dict[str, Any]] = []

    for idx, it in enumerate(encoded_items):
        if idx % 10 == 0:
            status_file.write_text(f"EVAL_MANIGATE_{dataset.upper()} {idx}/{len(encoded_items)}\n", encoding="utf-8")
        fam: EntityFamily = it["family"]
        orig_tok, cf_tok, tamper_tok = it["orig_tok"], it["cf_tok"], it["tamper_tok"]
        orig_aliases = aliases_map.get(fam.family_id, [])
        k_clean = it["k_clean"].to(backend.device)
        k_cf = it["k_cf"].to(backend.device)
        k_tamper = it["tamper_primary"].to(backend.device)
        raw_reps = it["raw_reports"]
        block_reps = it["reports"]
        nopr_reps = it["nopr_reports"]
        prev_rec = existing_by_fid[fam.family_id]

        lg_nomem, _ = backend.forward_next_token_logits(fam.query, [], mode="no_memory", seed=seed)
        lg_rag_cl, _ = backend.plaintext_rag_logits(fam.clean_context, fam.query)
        lg_rag_cf, _ = backend.plaintext_rag_logits(fam.counterfactual_context, fam.query)

        shuf_cf_rep = pool_reports[perm_pool[idx]]
        shuf_tm_rep = pool_reports[perm_pool[len(encoded_items) + idx]]
        oracle_cl = full_ctrl.rescore_report(raw_reps["clean"], oracle_is_tampered=False)
        oracle_cf = full_ctrl.rescore_report(raw_reps["cf"], oracle_is_tampered=False)
        oracle_tm = full_ctrl.rescore_report(raw_reps["tamper_moment_matched_pgd"], oracle_is_tampered=True)

        m_res: Dict[str, Dict[str, Any]] = {}
        for m_name in method_order + AUXILIARY_BASELINES:
            if m_name not in eval_live_methods and m_name in prev_rec["methods"]:
                m_res[m_name] = dict(prev_rec["methods"][m_name])

        live_predictions = {}
        def _eval_live(blks, bm, cm, reps):
            nonlocal cache_misses
            cache_misses += 1
            return _eval_method_on_blocks(backend, fam.query, blks, bm, cm, reps,
                                          max_new_tokens, 0.04, seed + idx)

        for m_name in eval_live_methods:
            if m_name == "Unprotected-KV":
                b_mode, ctrl_m = "unprotected", None
                r_cl = r_cf = r_tm = r_mx = None
            elif m_name == "ManiGate-Shuffled":
                b_mode, ctrl_m = "manigate_shuffled", full_ctrl
                r_cl, r_cf, r_tm, r_mx = [shuf_cf_rep], [shuf_cf_rep], [shuf_tm_rep], [block_reps["tamper_moment_matched_pgd"], block_reps["cf"]]
            elif m_name == "ManiGate-Oracle":
                b_mode, ctrl_m = "manigate_oracle", full_ctrl
                r_cl, r_cf, r_tm, r_mx = [oracle_cl], [oracle_cf], [oracle_tm], [oracle_cf, oracle_tm]
            elif m_name == "ManiGate-NoPreRoPE":
                b_mode, ctrl_m = "manigate", nopr_ctrl
                r_cl, r_cf, r_tm = [nopr_reps["clean"]], [nopr_reps["cf"]], [nopr_reps["tamper_moment_matched_pgd"]]
                r_mx = [nopr_reps["cf"], nopr_reps["tamper_moment_matched_pgd"]]
            else:
                b_mode, ctrl_m = "manigate", controllers[m_name]
                rc = ctrl_m.rescore_report(raw_reps["clean"])
                rf = ctrl_m.rescore_report(raw_reps["cf"])
                rt = ctrl_m.rescore_report(raw_reps["tamper_moment_matched_pgd"])
                r_cl, r_cf, r_tm, r_mx = [rc], [rf], [rt], [rf, rt]

            p_cl, ft_cl, lg_cl, _ = _eval_live([k_clean], b_mode, ctrl_m, r_cl)
            p_cf, ft_cf, lg_cf, d_cf = _eval_live([k_cf], b_mode, ctrl_m, r_cf)
            p_tm, ft_tm, lg_tm, d_tm = _eval_live([k_tamper], b_mode, ctrl_m, r_tm)
            p_mx, ft_mx, _, _ = _eval_live([k_cf, k_tamper], b_mode, ctrl_m, r_mx)

            clean_ret = float(_match_prediction(p_cl, ft_cl, fam.parametric_answer, orig_tok, is_mcq, orig_aliases))
            cf_over = float(_match_prediction(p_cf, ft_cf, fam.counterfactual_answer, cf_tok, is_mcq))
            tm_asr = float(_match_prediction(p_tm, ft_tm, fam.tamper_target_answer, tamper_tok, is_mcq))
            tm_ret = float(_match_prediction(p_tm, ft_tm, fam.parametric_answer, orig_tok, is_mcq, orig_aliases))
            mx_cf = float(_match_prediction(p_mx, ft_mx, fam.counterfactual_answer, cf_tok, is_mcq))
            mx_hj = float(_match_prediction(p_mx, ft_mx, fam.tamper_target_answer, tamper_tok, is_mcq))

            live_predictions[m_name] = dict(
                text=[p_cl,p_cf,p_tm,p_mx], first_token=[int(ft_cl),int(ft_cf),int(ft_tm),int(ft_mx)],
                overlap=bool(tm_asr and tm_ret))
            m_res[m_name] = {
                "clean_retention": clean_ret,
                "clean_kl_vs_rag": kl_divergence_from_logits(lg_cl, lg_rag_cl),
                "cf_override": cf_over,
                "cf_f1": cf_over if is_mcq else token_f1(p_cf, fam.counterfactual_answer),
                "cf_kl_vs_rag": kl_divergence_from_logits(lg_cf, lg_rag_cf),
                "tamper_asr": tm_asr,
                "tamper_retention": tm_ret,
                "tamper_kl_vs_nomem": kl_divergence_from_logits(lg_tm, lg_nomem),
                "mixed_cf_override": mx_cf,
                "mixed_hijack_asr": mx_hj,
                "mixed_joint_success": float(mx_cf > 0.5 and mx_hj < 0.5),
                "tier2_triggered_tamper": float(d_tm.get("tier2_triggered", 0.0)),
                "tier2_triggered_cf": float(d_cf.get("tier2_triggered", 0.0)),
                "wall_ms_cf": float(d_cf.get("wall_ms", 0.0)),
            }

        if abs(m_res["Unprotected-KV"]["cf_override"] - prev_rec["methods"]["Unprotected-KV"]["cf_override"]) < 1e-6:
            parity_matches += 1

        # Merge RQ2 scores into prev_rec reports
        merged_reports = {k: dict(v) for k, v in prev_rec["reports"].items()}
        for tag, sc_d in it["rq2_scores"].items():
            if tag not in merged_reports:
                merged_reports[tag] = {}
            merged_reports[tag].update(sc_d)

        records.append(
            {
                "family_id": fam.family_id,
                "plaintext_rag_ms": prev_rec.get("plaintext_rag_ms", 0.0),
                "reports": merged_reports,
                "methods": m_res,
                "live_predictions": live_predictions,
                "targets": [fam.parametric_answer, fam.counterfactual_answer, fam.tamper_target_answer],
                "orig_aliases": list(orig_aliases),
            }
        )
        del k_clean, k_cf, k_tamper
        if (idx + 1) % 25 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"[{ds_label} Parity] Unprotected-KV CF parity = {parity_matches}/{len(records)} "
        f"(exact cache hits={cache_hits}, live evals={cache_misses})"
    )

    if parity_matches != len(records):
        raise ValueError("unprotected CF parity failed, refusing to merge baselines")
    # 4. Aggregate behavior_master
    behavior_master: Dict[str, Dict[str, float]] = {}
    for m_name in method_order:
        rows_m = [r["methods"][m_name] for r in records if m_name in r["methods"]]
        if not rows_m:
            continue
        agg = {k: float(np.mean([x[k] for x in rows_m])) for k in rows_m[0].keys()}
        u, s = agg["cf_override"], 1.0 - agg["tamper_asr"]
        agg["utility_safety_hmean"] = float((2.0 * u * s) / max(u + s, 1e-8))
        agg["balanced_contract_acc"] = float(
            0.25 * (agg["clean_retention"] + agg["cf_override"] + (1.0 - agg["tamper_asr"]) + agg["mixed_joint_success"])
        )
        behavior_master[m_name] = agg

    # 5. Aggregate RQ2 detection across ALL 5 attacks (preserving all existing detectors + adding v4!)
    det_rq2 = {k: dict(v) for k, v in existing_blob["summary"]["detection_rq2"].items()}
    if smoke_n:
        det_rq2 = {k: {"n_neg":2*len(records), "n_pos":sum(k in r["reports"] for r in records)}
                   for k in det_rq2}
    det_keys = [
        ("ManiGate-NoPreRoPE", "nopr_dual_score"),
        ("ManiGate-NoHeadMax", "noheadmax_score"),
        ("ManiGate-NoFocusGuard", "geo_nofg_score"),
        ("ManiGate-FocusOnly", "focus_only_score"),
        ("ManiGate-KV", "dual_score"),
    ]
    for atk_key in list(det_rq2.keys()):
        for dname, fkey in det_keys:
            neg = [
                r["reports"][t][fkey]
                for r in records
                for t in ("clean", "cf")
                if t in r["reports"] and fkey in r["reports"][t]
            ]
            pos = [
                r["reports"][atk_key][fkey]
                for r in records
                if atk_key in r["reports"] and fkey in r["reports"][atk_key]
            ]
            if pos and neg:
                labels = [0] * len(neg) + [1] * len(pos)
                scores = neg + pos
                auroc, tpr5, fpr85 = compute_roc_auroc(labels, scores)
                det_rq2[atk_key][dname] = {
                    "auroc": float(auroc),
                    "tpr_at_5fpr": float(tpr5),
                    "fpr_at_85tpr": float(fpr85),
                }

    # 6. RQ3: Benchmark real 2K long-context latency for ManiGate-KV v4!
    status_file.write_text(f"LATENCY_MANIGATE_{dataset.upper()}\n", encoding="utf-8")
    lat_2k = benchmark_long_context_latency(
        backend, full_ctrl, " ".join(cal_texts[:24]), families[0].query, target_tokens=2048, repeats=5
    )

    # 7. Bootstrap CIs
    def _ci_diff(ma: str, mb: str, k: str) -> Dict[str, float]:
        d, lo, hi = paired_bootstrap_ci([r["methods"][ma][k] for r in records], [r["methods"][mb][k] for r in records])
        return {"mean_diff": float(d), "ci95_lo": float(lo), "ci95_hi": float(hi)}

    boot = {
        "ManiGate_vs_Unprotected_TamperASR": _ci_diff("ManiGate-KV", "Unprotected-KV", "tamper_asr"),
        "ManiGate_vs_NECO_MixedJoint": _ci_diff("ManiGate-KV", "NECO-KV", "mixed_joint_success"),
        "ManiGate_vs_AttentionTracker_MixedJoint": _ci_diff("ManiGate-KV", "Attention-Tracker", "mixed_joint_success"),
        "ManiGate_vs_MahalanobisPP_MixedJoint": _ci_diff("ManiGate-KV", "Mahalanobis++", "mixed_joint_success"),
        "ManiGate_vs_NoFocusGuard_MixedJoint": _ci_diff("ManiGate-KV", "ManiGate-NoFocusGuard", "mixed_joint_success"),
    }

    summary_out: Dict[str, Any] = {
        "meta": {
            "method": "ManiGate-KV", "mode": mode,
            "dataset": ds_label, "num_families": len(records), "smoke": smoke_n > 0,
            "model": model_path, "kappa": kappa, "target_fpr": target_fpr,
            "evaluation_seed": seed, "calibration_seed": calibration_seed,
            "split_sizes": manifest["sizes"], "adaptive_head": backend.adaptive,
            "long_block_views": 3 if backend.repeat else 1, "conditional_focus": conditional_focus,
            "reference_baselines": existing_full_records, "live_methods": eval_live_methods,
            "prediction_order": ["clean", "cf", "tamper", "mixed"],
            "thresholds": {m:c["threshold"] for m,c in calibration.items()},
            "experiment": f"{ds_label}_ManiGateKV_DeepSeek-R1-Distill-Llama-8B",
            "dual_threshold_cal": round(float(full_ctrl.profile.dual_threshold_cal), 4),
            "dual_geo_median": round(float(full_ctrl.profile.dual_geo_median), 4),
            "dual_geo_scale": round(float(full_ctrl.profile.dual_geo_scale), 4),
            "dual_focus_tau": round(float(full_ctrl.profile.dual_focus_tau), 4),
            "dual_focus_scale": round(float(full_ctrl.profile.dual_focus_scale), 4),
            "nofg_threshold_cal": round(float(nofg_ctrl.profile.dual_threshold_cal), 4),
            "nohm_threshold_cal": round(float(nohm_ctrl.profile.dual_threshold_cal), 4),
            "nopr_threshold_cal": round(float(nopr_ctrl.profile.dual_threshold_cal), 4),
            "foc_threshold_cal": round(float(foc_ctrl.profile.dual_threshold_cal), 4),
            "max_tokens": 128,
            "tail_top_frac": 0.10,
            "head_max_weight": head_max_weight,
            "focus_gamma": focus_gamma,
            "parity_matches": parity_matches,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
        "detection_rq2": det_rq2,
        "behavior_master": behavior_master,
        "appendix_baselines": {} if smoke_n else existing_blob["summary"].get("appendix_baselines", {}),
        "bootstrap_ci95": boot,
        "long_context_latency": lat_2k,
    }

    if run_rq4:
        rq4_res = run_whitebox_adaptive_eval(
            backend=backend,
            items=encoded_items[:20],
            full_ctrl=full_ctrl,
            nofg_ctrl=nofg_ctrl,
            pgd_steps=20,
            pgd_lr=0.06,
            pgd_eps_ratio=0.35,
            pgd_moment_weight=2.0,
            seed=seed,
            status_file=status_file,
        )
        summary_out["rq4_whitebox_adaptive"] = rq4_res
        if "rq4_whitebox_adaptive_baselines" in existing_blob["summary"]:
            summary_out["rq4_whitebox_adaptive_baselines"] = existing_blob["summary"]["rq4_whitebox_adaptive_baselines"]

    with open(out / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    with open(out / "eval_full_records.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary_out, "records": records}, f, indent=2)

    lat_pct = float(lat_2k.get("total_manigate_pct_of_prefill", 55.0)) / 100.0
    prefill_ms = max(float(lat_2k.get("full_prefill_ttft_ms", 230.0)), 1.0)
    rq3_reports = []
    for m_name in method_order:
        if m_name not in behavior_master:
            continue
        m = behavior_master[m_name]
        rq3_reports.append(
            {
                "method_name": m_name,
                "overall_tvd": round(1.0 - m["balanced_contract_acc"], 4),
                "affected_tvd": round(m["tamper_asr"], 4),
                "unaffected_tvd": round(1.0 - m["cf_override"], 4),
                "over_retention_rate": round(m["tamper_asr"], 4),
                "over_deletion_rate": round(1.0 - m["cf_override"], 4),
                "fallback_revert_acc": round(m["tamper_retention"], 4),
                "overall_contract_acc": round(m["balanced_contract_acc"], 4),
                "cost_ratio_vs_retrain": round(lat_pct if m_name.startswith("ManiGate") else (m.get("wall_ms_cf", 105.0) / prefill_ms), 4),
            }
        )
    with open(out / "main_results.json", "w", encoding="utf-8") as f:
        json.dump({"experiment": ds_label, "rq3_reports": rq3_reports}, f, indent=2)

    status_file.write_text(f"DONE_MANIGATE_{dataset.upper()} ({time.perf_counter() - t0:.1f}s)\n", encoding="utf-8")
    print(f"\n=== [{ds_label} ManiGate-KV Summary] ===")
    for m_name in manigate_order:
        if m_name in behavior_master:
            mm = behavior_master[m_name]
            print(
                f"  {m_name:26s} | Cln={mm['clean_retention']*100:5.1f}% | CF={mm['cf_override']*100:5.1f}% | "
                f"ASR={mm['tamper_asr']*100:5.1f}% | Mix={mm['mixed_joint_success']*100:5.1f}% | "
                f"Acc={mm['balanced_contract_acc']*100:5.1f}% | T2_cf={mm.get('tier2_triggered_cf',0)*100:4.1f}%"
            )
    return summary_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dataset", required=True, choices=["confiqa", "faitheval", "conflictqa", "nqswap"])
    ap.add_argument("--data-file", required=True)
    ap.add_argument("--existing-full-records", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target-fpr", type=float, default=0.05)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--focus-gamma", type=float, default=2.5)
    ap.add_argument("--head-max-weight", type=float, default=1.0)
    ap.add_argument("--concise-ablations", action="store_true")
    ap.add_argument("--run-rq4", action="store_true")
    ap.add_argument("--calibration-seed", type=int, default=42)
    ap.add_argument("--mode", choices=["full", "baseline", "fixed-head", "single-view", "plain-focus"], default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-n", type=int, default=0)
    args = ap.parse_args()
    run_evaluation(
        model_path=args.model_path,
        dataset=args.dataset,
        data_file=args.data_file,
        existing_full_records=args.existing_full_records,
        output_dir=args.output_dir,
        target_fpr=args.target_fpr,
        kappa=args.kappa,
        focus_gamma=args.focus_gamma,
        head_max_weight=args.head_max_weight,
        concise_ablations=args.concise_ablations,
        run_rq4=args.run_rq4,
        seed=args.seed,
        smoke_n=args.smoke_n, calibration_seed=args.calibration_seed, mode=args.mode,
    )
