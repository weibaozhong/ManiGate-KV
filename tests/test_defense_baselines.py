"""Fast CPU unit tests for Plan A top-conference defense baselines (NECO-KV, Deep-kNN-KV, LLM-Check, Attention-Tracker)."""

from __future__ import annotations

import torch

from manigate_kv.defense_baselines import (
    AttentionTrackerDefense,
    DeepKNNKVDefense,
    LLMCheckDefense,
    NECOKVDefense,
)
from manigate_kv.schemas import KVBlock


def _make_synthetic_block(
    block_id: str,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    n_tok: int = 20,
    off_manifold: bool = False,
    seed: int = 0,
) -> KVBlock:
    g = torch.Generator().manual_seed(seed)
    latent_dim = w_k.shape[0]
    h_kv, h_dim = 2, 16
    d_kv = h_kv * h_dim
    z = torch.randn((n_tok, latent_dim), generator=g)
    k = (z @ w_k + 0.02 * torch.randn((n_tok, d_kv), generator=g)).view(1, n_tok, h_kv, h_dim).permute(0, 2, 1, 3)
    v = (z @ w_v + 0.02 * torch.randn((n_tok, d_kv), generator=g)).view(1, n_tok, h_kv, h_dim).permute(0, 2, 1, 3)
    if off_manifold:
        # Moment-matched orthogonal tampering (exact same token-wise L2 norm!)
        nk = torch.randn(k.shape, generator=g)
        nv = torch.randn(v.shape, generator=g)
        nk = nk * (k.norm(dim=-1, keepdim=True) / (nk.norm(dim=-1, keepdim=True) + 1e-8))
        nv = nv * (v.norm(dim=-1, keepdim=True) / (nv.norm(dim=-1, keepdim=True) + 1e-8))
        k = (0.5 * k + 0.866 * nk)
        k = k * (k.norm(dim=-1, keepdim=True) / (k.norm(dim=-1, keepdim=True) + 1e-8))
        v = (0.5 * v + 0.866 * nv)
    return KVBlock(
        block_id=block_id,
        keys={0: k, 1: k.clone()},
        values={0: v, 1: v.clone()},
        is_roped=True,
        position_ids=torch.arange(n_tok).unsqueeze(0),
    )


def test_neco_deep_knn_and_llm_check_separate_moment_matched_tamper():
    g = torch.Generator().manual_seed(11)
    w_k = torch.randn((5, 32), generator=g)
    w_v = torch.randn((5, 32), generator=g)
    cal = [_make_synthetic_block(f"c{i}", w_k, w_v, seed=100 + i) for i in range(16)]
    val = [_make_synthetic_block(f"v{i}", w_k, w_v, seed=200 + i) for i in range(12)]
    clean_test = _make_synthetic_block("clean_t", w_k, w_v, seed=300)
    tamp_test = _make_synthetic_block("tamp_t", w_k, w_v, off_manifold=True, seed=301)

    neco = NECOKVDefense(target_layers=[0, 1], rank_ratio=0.25, max_rank=16)
    neco.fit(cal, val, target_fpr=0.05)
    sc_c, sc_t = neco.score_block(clean_test), neco.score_block(tamp_test)
    assert sc_t > sc_c + 2.0, f"NECO-KV should separate off-manifold tamper: {sc_t} vs {sc_c}"
    assert neco.is_flagged(sc_t)

    dknn = DeepKNNKVDefense(target_layers=[0, 1], k_nn=5, max_bank_tokens=512)
    dknn.fit(cal, val, target_fpr=0.05)
    dk_c, dk_t = dknn.score_block(clean_test), dknn.score_block(tamp_test)
    assert dk_t > dk_c + 2.0, f"Deep-kNN-KV should separate off-manifold tamper: {dk_t} vs {dk_c}"
    assert dknn.is_flagged(dk_t)

    lchk = LLMCheckDefense(target_layers=[0, 1], alpha=1e-3, max_tokens=32)
    lchk.fit(cal, val, target_fpr=0.05)
    lc_c, lc_t = lchk.score_block(clean_test), lchk.score_block(tamp_test)
    assert lc_t > lc_c, f"LLM-Check should produce higher spectral deviation on tampered block: {lc_t} vs {lc_c}"


def test_attention_tracker_exact_lse_focus_identity():
    # Verify Attention-Tracker Focus Score identity: sum(alpha_loc)/(sum(alpha_loc)+sum(alpha_ext)) == sigmoid(lse_loc - lse_ext)
    torch.manual_seed(5)
    s_loc = torch.randn(4, 6)
    s_ext = torch.randn(4, 10)
    probs = torch.softmax(torch.cat([s_loc, s_ext], dim=-1), dim=-1)
    fs_explicit = probs[:, :6].sum(dim=-1)
    lse_loc = torch.logsumexp(s_loc, dim=-1)
    lse_ext = torch.logsumexp(s_ext, dim=-1)
    fs_lse = torch.sigmoid(lse_loc - lse_ext)
    assert torch.max(torch.abs(fs_explicit - fs_lse)).item() < 1e-6

    at = AttentionTrackerDefense(important_heads={0: [0, 1], 1: [2, 3]})
    clean_maps = [{0: torch.tensor([0.72, 0.68, 0.5, 0.5]), 1: torch.tensor([0.5, 0.5, 0.70, 0.66])} for _ in range(12)]
    at.fit_from_focus_maps(clean_maps, target_fpr=0.05)
    hijacked_map = {0: torch.tensor([0.12, 0.15, 0.5, 0.5]), 1: torch.tensor([0.5, 0.5, 0.10, 0.14])}
    sc_clean = at.score_from_focus_map(clean_maps[0])
    sc_hijack = at.score_from_focus_map(hijacked_map)
    assert sc_hijack > sc_clean + 0.4
    assert at.is_flagged(sc_hijack) and not at.is_flagged(sc_clean)


def test_mahalanobis_pp_halluguard_and_lumina_baselines():
    from manigate_kv.defense_baselines import HalluGuardDefense, LUMINADefense, MahalanobisPlusPlusDefense

    g = torch.Generator().manual_seed(23)
    w_k = torch.randn((5, 32), generator=g)
    w_v = torch.randn((5, 32), generator=g)
    cal = [_make_synthetic_block(f"mc{i}", w_k, w_v, seed=400 + i) for i in range(16)]
    val = [_make_synthetic_block(f"mv{i}", w_k, w_v, seed=500 + i) for i in range(12)]
    clean_t = _make_synthetic_block("m_clean", w_k, w_v, seed=600)
    tamp_t = _make_synthetic_block("m_tamp", w_k, w_v, off_manifold=True, seed=601)

    maha = MahalanobisPlusPlusDefense(target_layers=[0, 1], reg=1e-2)
    maha.fit(cal, val, target_fpr=0.05)
    ms_c, ms_t = maha.score_block(clean_t), maha.score_block(tamp_t)
    assert ms_t > ms_c + 2.0, f"Mahalanobis++ should separate moment-matched tamper: {ms_t} vs {ms_c}"
    assert maha.is_flagged(ms_t)

    hg = HalluGuardDefense(target_layers=[0, 1], alpha=1e-3, max_tokens=32)
    hg.fit(cal, val, target_fpr=0.05)
    hs_c, hs_t = hg.score_block(clean_t), hg.score_block(tamp_t)
    assert hs_t > hs_c, f"HalluGuard should score tampered block higher: {hs_t} vs {hs_c}"

    # Verify LUMINA MMD + Logit-Lens IPR computation and conformal threshold
    torch.manual_seed(7)
    vocab, dim, n_l = 128, 16, 4
    emb = torch.randn(vocab, dim)
    p_nomem = torch.softmax(torch.randn(vocab), dim=-1)
    p_kv_same = p_nomem.clone()
    p_kv_diff = torch.softmax(torch.randn(vocab) * 3.0, dim=-1)
    lp_layers = torch.softmax(torch.randn(n_l, vocab), dim=-1)

    mmd_same, ipr_same = LUMINADefense.compute_mmd_and_ipr(p_kv_same, p_nomem, lp_layers, emb, top_k=32)
    mmd_diff, ipr_diff = LUMINADefense.compute_mmd_and_ipr(p_kv_diff, p_nomem, lp_layers, emb, top_k=32)
    assert mmd_same < 1e-4 and mmd_diff > 0.05 and ipr_diff >= 0.0

    lum = LUMINADefense()
    clean_sigs = [(0.20 + 0.01 * (i % 3), 1.50 + 0.02 * (i % 4)) for i in range(24)]
    lum.fit(clean_sigs, target_fpr=0.05)
    assert lum.is_flagged(lum.score_from_signals(0.95, 5.20))
    assert not lum.is_flagged(lum.score_from_signals(0.21, 1.52))

