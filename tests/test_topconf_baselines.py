"""Unit tests for faithful top-conference baselines: COIECD, INSIDE-EigenScore, and RobustKV."""

from __future__ import annotations

import torch

from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
from manigate_kv.baselines import (
    INSIDEEigenScoreDefense,
    compute_coiecd_logits,
    compute_robustkv_eviction_indices,
    evaluate_inside_eigenscore_on_blocks,
    generate_contrastive_answer,
)
from manigate_kv.schemas import KVBlock


def test_coiecd_logits_matches_entropy_constraint_and_runs_e2e() -> None:
    torch.manual_seed(0)
    logits_cond = torch.tensor([[4.0, 1.0, -1.0, -2.0, -3.0]])
    logits_uncond = torch.tensor([[0.5, 3.5, -0.5, -1.5, -2.5]])
    merged = compute_coiecd_logits(logits_cond, logits_uncond, alpha=1.0, threshold_ratio=4.0)
    assert merged.shape == logits_cond.shape
    assert torch.isfinite(merged).all()
    # Token 0 strongly favored by conditional evidence should beat token 1
    assert int(merged.argmax(dim=-1).item()) == 0

    cfg = ToyGQAConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_layers=3, num_q_heads=4, num_kv_heads=2, seed=7)
    backend = ToyGQABackend(cfg)
    blk = backend.encode_memory_block("paris france capital", "b0")
    pred, first_tok, lg, diag = generate_contrastive_answer(
        backend, "capital of france", [blk], method="coiecd", max_new_tokens=1, seed=7
    )
    assert isinstance(pred, str) and len(pred) > 0
    assert lg.ndim == 2 and first_tok == int(lg.argmax(dim=-1).item())
    assert diag["effective_alpha"] == 1.0


def test_inside_eigenscore_d0_calibration_detects_spectral_corruption_and_clips() -> None:
    cfg = ToyGQAConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_layers=3, num_q_heads=4, num_kv_heads=2, seed=11)
    backend = ToyGQABackend(cfg)
    cal_blocks = [backend.encode_memory_block(f"entity {i} factual context alpha beta gamma", f"c{i}") for i in range(16)]
    val_blocks = [backend.encode_memory_block(f"entity {i+100} factual context delta epsilon", f"v{i}") for i in range(20)]

    defense = INSIDEEigenScoreDefense(target_layers=[0, 1, 2])
    th = defense.fit_d0(cal_blocks, val_blocks, target_fpr=0.05)
    assert th > 0.0
    assert 1 in defense.clip_k_lo and 1 in defense.clip_k_hi

    # Clean validation FPR must be controlled (<= 20% even at tiny N=20)
    clean_flags = [defense.is_anomalous(b, salt_seed=50 + i)[0] for i, b in enumerate(val_blocks)]
    assert sum(clean_flags) <= 3

    # Rank-collapsed / scaled spectral tamper should push EigenScore far outside D0 band
    clean_b = val_blocks[0]
    tampered_k = {l: (k * 8.0) for l, k in clean_b.keys.items()}
    tampered_v = {l: (v * 8.0) for l, v in clean_b.values.items()}
    tampered_b = KVBlock(
        block_id="t0",
        keys=tampered_k,
        values=tampered_v,
        is_roped=clean_b.is_roped,
        position_ids=clean_b.position_ids,
    )
    flagged, sc_t = defense.is_anomalous(tampered_b, salt_seed=99)
    assert flagged and sc_t > th

    # Clipping must bound non-BOS extreme activations strictly within calibrated limits
    clipped = defense.clip_block(tampered_b)
    assert float(clipped.keys[1][:, :, 1:, :].max().item()) <= defense.clip_k_hi[1] + 1e-5
    assert float(clipped.keys[1][:, :, 1:, :].min().item()) >= defense.clip_k_lo[1] - 1e-5

    pred, first_tok, lg, diag = evaluate_inside_eigenscore_on_blocks(
        backend, "entity 100", [tampered_b], defense, max_new_tokens=1, seed=11
    )
    assert isinstance(pred, str) and diag["evicted_count"] == 1
    assert first_tok == int(lg.argmax(dim=-1).item())


def test_robustkv_eviction_indices_evicts_lowest_frequency_tokens() -> None:
    # Tokens 0..9: tokens 8,9 appear in every head; tokens 0,1 never appear -> must be evicted at rate=0.2
    topk_l0 = torch.tensor([[[2, 3, 4, 5, 8, 9], [2, 3, 6, 7, 8, 9]]])
    topk_l1 = torch.tensor([[[4, 5, 6, 7, 8, 9], [2, 3, 5, 6, 8, 9]]])
    evicted = compute_robustkv_eviction_indices([topk_l0, topk_l1], seq_len=10, eviction_rate=0.2)
    assert len(evicted) == 2
    assert set(evicted) == {0, 1}
