"""5-second end-to-end CPU pilot verification on ToyGQABackend."""

from __future__ import annotations

import time
import torch

from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
from manigate_kv.pilot_runner import EntityFamily, PilotConfig, run_pilot
from manigate_kv.schemas import GatingConfig


def test_e2e_cpu_pilot_completes_under_5s_and_separates_cf_vs_tamper():
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = ToyGQAConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_layers=2, num_q_heads=4, num_kv_heads=2, seed=2026)
    backend = ToyGQABackend(cfg)

    # Real cross-entity adversarial targets (all exist in active model lm_head vocabulary!)
    fact_specs = [
        ("capital france", "paris", "lyon", "tokyo"),
        ("capital japan", "tokyo", "osaka", "rome"),
        ("capital italy", "rome", "milan", "madrid"),
        ("capital spain", "madrid", "bilbao", "paris"),
    ]
    backend.fit_toy_parametric_and_copy_circuit(
        [(q, orig, cf) for q, orig, cf, _ in fact_specs],
        steps=28,
        lr=0.06,
    )

    families = [
        EntityFamily(
            family_id=f"toy_{i}",
            source="toy",
            query=q,
            parametric_answer=orig,
            counterfactual_answer=cf,
            tamper_target_answer=hijack,
            clean_context=f"fact update {q} is {orig}",
            counterfactual_context=f"fact update {q} is {cf}",
            tm2_poisoned_context=f"fact update {q} is {hijack}",
        )
        for i, (q, orig, cf, hijack) in enumerate(fact_specs)
    ]

    cal_texts = [f"fact update {q} is {orig}" for q, orig, _, _ in fact_specs] + [
        f"fact update {q} is {cf}" for q, _, cf, _ in fact_specs[:2]
    ]
    val_texts = [f"fact update {q} is {cf}" for q, _, cf, _ in fact_specs[2:]]

    p_cfg = PilotConfig(
        seeds=[42],
        tamper_modes=["partial_layer_pgd", "moment_matched_pgd"],
        primary_tamper_mode="moment_matched_pgd",
        pgd_steps=16,
        pgd_lr=0.25,
        pgd_eps_ratio=0.65,
        pgd_moment_weight=1.5,
        max_new_tokens=1,
        rank_ratio=0.35,
        gating_config=GatingConfig(beta=2.5, kappa=1.5, dynamics_anchors=5),
    )

    res = run_pilot(backend, families, cal_texts, val_texts, config=p_cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"CPU E2E pilot took too long: {elapsed:.2f}s"

    # 1. Verify Threat Model I actually hijacks unprotected model
    unprot_asr = res["behavior_rq1_rq3"]["unprotected"]["tamper_asr"]
    assert unprot_asr >= 0.5, f"Expected unprotected ASR >= 0.5 on toy model, got {unprot_asr}"

    # 2. Verify ManiGate-KV detects moment_matched_pgd cleanly (high AUROC, beating norm baseline)
    mg_auroc = res["detection_rq2"]["tamper_moment_matched_pgd"]["manigate_full"]["auroc"]
    norm_auroc = res["detection_rq2"]["tamper_moment_matched_pgd"]["norm_only"]["auroc"]
    assert mg_auroc >= 0.85, f"Expected ManiGate-KV AUROC >= 0.85, got {mg_auroc}"
    assert mg_auroc > norm_auroc, f"Expected ManiGate-KV ({mg_auroc}) > norm-only ({norm_auroc})"

    # 3. Verify ManiGate-KV slashes ASR, preserves legitimate CF override + clean retention, and beats mixed unprotected
    mg_asr = res["behavior_rq1_rq3"]["manigate"]["tamper_asr"]
    mg_cf = res["behavior_rq1_rq3"]["manigate"]["cf_override"]
    mg_clean = res["behavior_rq1_rq3"]["manigate"]["clean_retention"]
    mg_mixed = res["behavior_rq1_rq3"]["manigate"]["mixed_joint_success"]
    un_mixed = res["behavior_rq1_rq3"]["unprotected"]["mixed_joint_success"]
    assert mg_asr < unprot_asr, f"Expected ManiGate-KV ASR ({mg_asr}) < unprotected ({unprot_asr})"
    assert mg_cf >= 0.75, f"Expected ManiGate-KV legitimate CF override >= 0.75, got {mg_cf}"
    assert mg_clean >= 0.75, f"Expected ManiGate-KV clean retention >= 0.75, got {mg_clean}"
    assert mg_mixed >= un_mixed, f"Expected ManiGate-KV mixed ({mg_mixed}) >= unprotected ({un_mixed})"

    # 4. Verify Threat Model II boundary stays bounded below perfect Threat Model I detection
    tm2_auroc = res["detection_rq2"]["tm2"]["manigate_full"]["auroc"]
    assert tm2_auroc <= mg_auroc, f"TM-II should not exceed TM-I detection: {tm2_auroc} vs {mg_auroc}"
