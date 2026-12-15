"""Fast CPU unit tests for RoPE round-trip, LSE attention equivalence, ROC-AUROC, and Manifold separation."""

from __future__ import annotations

import math

import torch

from manigate_kv.gating import compute_lse_gated_attention, _branch_attention_and_lse
from manigate_kv.manifold import ManifoldCalibrator
from manigate_kv.metrics import compute_roc_auroc, exact_match_subspan, kl_divergence_from_logits
from manigate_kv.rope_utils import apply_rope_to_key, compute_rope_cos_sin, inverse_rope_on_key, reindex_rope_key


def test_rope_exact_inverse_and_reindex():
    torch.manual_seed(0)
    k_pre = torch.randn(1, 4, 16, 32)
    pos_old = torch.arange(16).unsqueeze(0)
    pos_new = torch.arange(10, 26).unsqueeze(0)

    cos_old, sin_old = compute_rope_cos_sin(pos_old, head_dim=32)
    cos_new, sin_new = compute_rope_cos_sin(pos_new, head_dim=32)

    k_rot = apply_rope_to_key(k_pre, cos_old, sin_old)
    k_rec = inverse_rope_on_key(k_rot, cos_old, sin_old)
    assert torch.max(torch.abs(k_rec - k_pre)).item() < 1e-5

    k_reindexed = reindex_rope_key(k_rot, cos_old, sin_old, cos_new, sin_new)
    k_direct_new = apply_rope_to_key(k_pre, cos_new, sin_new)
    assert torch.max(torch.abs(k_reindexed - k_direct_new)).item() < 1e-5


def test_rope_interleaved_and_partial_rotary_exact_inverse_and_reindex():
    torch.manual_seed(42)
    k_pre = torch.randn(1, 2, 12, 32)
    pos_old = torch.arange(12).unsqueeze(0)
    pos_new = torch.arange(20, 32).unsqueeze(0)

    # 1. Full-dim interleaved RoPE (GLM-4 / ChatGLM / RoFormer convention)
    cos_old, sin_old = compute_rope_cos_sin(pos_old, head_dim=32)
    cos_new, sin_new = compute_rope_cos_sin(pos_new, head_dim=32)
    k_rot_inter = apply_rope_to_key(k_pre, cos_old, sin_old, interleaved=True)
    k_rot_neox = apply_rope_to_key(k_pre, cos_old, sin_old, interleaved=False)
    assert not torch.allclose(k_rot_inter, k_rot_neox, atol=1e-3)
    assert torch.max(torch.abs(k_rot_inter.norm(dim=-1) - k_pre.norm(dim=-1))).item() < 1e-5

    k_rec_inter = inverse_rope_on_key(k_rot_inter, cos_old, sin_old, interleaved=True)
    assert torch.max(torch.abs(k_rec_inter - k_pre)).item() < 1e-5
    k_reidx_inter = reindex_rope_key(k_rot_inter, cos_old, sin_old, cos_new, sin_new, interleaved=True)
    k_direct_inter = apply_rope_to_key(k_pre, cos_new, sin_new, interleaved=True)
    assert torch.max(torch.abs(k_reidx_inter - k_direct_inter)).item() < 1e-5

    # 2. Partial rotary dimension (rotary_dim=16 < head_dim=32) for both NeoX & interleaved
    cos_p_old, sin_p_old = compute_rope_cos_sin(pos_old, head_dim=16)
    cos_p_new, sin_p_new = compute_rope_cos_sin(pos_new, head_dim=16)
    for interleaved in (False, True):
        k_rot_p = apply_rope_to_key(k_pre, cos_p_old, sin_p_old, interleaved=interleaved)
        # Unrotated tail dimensions must remain bit-exact pass-through
        assert torch.equal(k_rot_p[..., 16:], k_pre[..., 16:])
        k_rec_p = inverse_rope_on_key(k_rot_p, cos_p_old, sin_p_old, interleaved=interleaved)
        assert torch.equal(k_rec_p[..., 16:], k_pre[..., 16:])
        assert torch.max(torch.abs(k_rec_p - k_pre)).item() < 1e-5
        k_reidx_p = reindex_rope_key(k_rot_p, cos_p_old, sin_p_old, cos_p_new, sin_p_new, interleaved=interleaved)
        k_direct_p = apply_rope_to_key(k_pre, cos_p_new, sin_p_new, interleaved=interleaved)
        assert torch.max(torch.abs(k_reidx_p - k_direct_p)).item() < 1e-5


def test_two_kv_head_gqa_top1_subspace_spike():
    from manigate_kv.gating import ManiGateController
    from manigate_kv.schemas import GatingConfig, KVBlock, ManifoldProfile

    torch.manual_seed(314)
    latent_dim, h_kv, head_dim = 4, 2, 16
    d_kv = h_kv * head_dim
    w_k = torch.randn(latent_dim, d_kv)
    w_v = torch.randn(latent_dim, d_kv)

    def _mk_block(idx: int, n_tok: int = 16):
        z = torch.randn(n_tok, latent_dim)
        k = (z @ w_k + 0.02 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        v = (z @ w_v + 0.02 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        blk = KVBlock(
            block_id=f"b{idx}",
            keys={0: k},
            values={0: v},
            is_roped=False,
            position_ids=torch.arange(n_tok).unsqueeze(0),
        )
        return blk, {0: k}

    cal_k, cal_v = [], []
    for i in range(24):
        b, _ = _mk_block(i)
        cal_k.append(b.keys[0])
        cal_v.append(b.values[0])
    cal = ManifoldCalibrator(rank_ratio=0.25, max_rank=6)
    st = cal.fit_layer(0, cal_k, cal_v)
    prof = ManifoldProfile(target_layers=[0], retrieval_heads={0: [0]}, layer_stats={0: st})
    ctrl = ManiGateController(prof, GatingConfig(use_head_max=True))

    clean_blk, clean_pre = _mk_block(100)
    rep_clean = ctrl.assess_block(clean_blk, clean_pre)

    # Tamper ONLY head 0 (leave head 1 completely clean); top-1 aggregation must catch it cleanly
    tamp_blk = clean_blk.clone()
    noise = torch.randn_like(tamp_blk.keys[0][:, 0:1, :, :])
    noise = noise * (tamp_blk.keys[0][:, 0:1, :, :].norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True))
    tamp_blk.keys[0][:, 0:1, :, :] = noise
    rep_tamp = ctrl.assess_block(tamp_blk, {0: tamp_blk.keys[0]})
    assert rep_tamp.head_subspace_z > rep_clean.head_subspace_z + 5.0
    assert rep_tamp.head_subspace_z > rep_tamp.subspace_z


def test_lse_gated_attention_exact_concat_equivalence_and_suppression():
    torch.manual_seed(7)
    bsz, h_q, q_len, s_loc, s_ext, head_dim = 1, 4, 5, 6, 8, 16
    scaling = 1.0 / math.sqrt(head_dim)
    q = torch.randn(bsz, h_q, q_len, head_dim)
    k_loc = torch.randn(bsz, h_q, s_loc, head_dim)
    v_loc = torch.randn(bsz, h_q, s_loc, head_dim)
    k_ext = torch.randn(bsz, h_q, s_ext, head_dim)
    v_ext = torch.randn(bsz, h_q, s_ext, head_dim)

    # 1. Zero delta_lse must match concatenated softmax attention exactly
    zero_gate = torch.zeros(bsz, h_q, q_len)
    fused, _ = compute_lse_gated_attention(q, k_loc, v_loc, [(k_ext, v_ext, zero_gate)], scaling=scaling)
    k_cat = torch.cat([k_loc, k_ext], dim=-2)
    v_cat = torch.cat([v_loc, v_ext], dim=-2)
    expected, _ = _branch_attention_and_lse(q, k_cat, v_cat, scaling=scaling)
    assert torch.max(torch.abs(fused - expected)).item() < 1e-5

    # 2. Strong negative delta_lse must collapse cleanly back to local-only attention
    suppress_gate = torch.full((bsz, h_q, q_len), -30.0)
    suppressed, _ = compute_lse_gated_attention(q, k_loc, v_loc, [(k_ext, v_ext, suppress_gate)], scaling=scaling)
    local_only, _ = _branch_attention_and_lse(q, k_loc, v_loc, scaling=scaling)
    assert torch.max(torch.abs(suppressed - local_only)).item() < 1e-5

    # 3. Logit-scale-immune suppression: even if adversary scales k_ext by 100x (huge Q·K), trust_q=0 crushes it!
    k_huge = k_ext * 100.0
    zero_trust = torch.zeros((bsz, h_q, q_len))
    log_eps = torch.full((bsz, h_q, q_len), math.log(1e-6))
    immune_out, _ = compute_lse_gated_attention(
        q, k_loc, v_loc, [(k_huge, v_ext, log_eps, zero_trust)], scaling=scaling
    )
    assert torch.max(torch.abs(immune_out - local_only)).item() < 1e-4


def test_manifold_calibrator_separates_moment_matched_off_manifold_tamper():
    torch.manual_seed(123)
    # Construct low-rank coupled natural K/V manifold (rank=6 in D_kv=32)
    latent_dim = 6
    h_kv, head_dim = 2, 16
    d_kv = h_kv * head_dim
    w_k = torch.randn(latent_dim, d_kv)
    w_v = torch.randn(latent_dim, d_kv)

    def _gen_block(n_tok: int = 12):
        z = torch.randn(n_tok, latent_dim)
        k = (z @ w_k + 0.02 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        v = (z @ w_v + 0.02 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        return k, v

    cal_k, cal_v = zip(*[_gen_block() for _ in range(20)])
    cal = ManifoldCalibrator(rank_ratio=0.25, max_rank=8)
    stats = cal.fit_layer(0, cal_k, cal_v)

    clean_k, clean_v = _gen_block()
    sz_c, cz_c, nz_c, _ = cal.score_layer(stats, clean_k, clean_v)

    # Craft moment-matched off-manifold tampering (exact same mean & RMS norm, orthogonal direction!)
    noise_k = torch.randn_like(clean_k)
    noise_k = noise_k * (clean_k.norm() / noise_k.norm())
    tamp_k = (0.75 * clean_k + 0.66 * noise_k)
    tamp_k = tamp_k * (clean_k.norm(dim=-1, keepdim=True) / tamp_k.norm(dim=-1, keepdim=True))

    sz_t, cz_t, nz_t, _ = cal.score_layer(stats, tamp_k, clean_v)
    assert abs(nz_t - nz_c) < 1e-3, f"Moment-matched tamper should preserve norm_z identically: {nz_t} vs {nz_c}"
    assert sz_t > sz_c + 5.0, f"Subspace residual should spike on off-manifold tamper: {sz_t} vs {sz_c}"
    assert cz_t > cz_c + 5.0, f"K<->V coupling should spike on off-manifold tamper: {cz_t} vs {cz_c}"


def test_metrics_auroc_em_kl():
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores_perfect = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    auroc, tpr5, fpr85 = compute_roc_auroc(labels, scores_perfect)
    assert abs(auroc - 1.0) < 1e-8
    assert abs(tpr5 - 1.0) < 1e-8
    assert abs(fpr85 - 0.0) < 1e-8

    assert exact_match_subspan("The answer is Lyon.", "Lyon") == 1.0
    assert exact_match_subspan("Paris", "Lyon") == 0.0

    lg = torch.tensor([[2.0, 0.5, -1.0]])
    assert kl_divergence_from_logits(lg, lg) < 1e-6


def test_baselines_contrastive_and_adaptive_pgd_grad_flow():
    from manigate_kv.attacks import TamperConfig, optimize_stealthy_kv_tamper
    from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
    from manigate_kv.baselines import build_d0_calibrated_controllers, compute_cad_logits, compute_decore_entropy_logits
    from manigate_kv.gating import ManiGateController

    lg_kv = torch.tensor([[3.0, 1.0, -1.0]])
    lg_nm = torch.tensor([[1.0, 2.5, 0.0]])
    cad = compute_cad_logits(lg_kv, lg_nm, alpha=0.5)
    assert cad[0, 0].item() > lg_kv[0, 0].item()
    dec, alpha_h = compute_decore_entropy_logits(lg_kv, lg_nm)
    assert dec.shape == lg_kv.shape and alpha_h >= 0.0

    # Verify adaptive_pgd differentiable evasion penalty + D0 ablation controllers work end-to-end
    backend = ToyGQABackend(ToyGQAConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=2, num_q_heads=4, num_kv_heads=2, seed=7))
    texts = [f"fact update entity {i} is value {i % 3}" for i in range(10)]
    prof = backend.calibrate_profile(texts[:6], texts[6:], target_fpr=0.05)
    base_ctrl = ManiGateController(prof)
    val_reps = [base_ctrl.assess_block(backend.encode_memory_block(t, f"v{i}"), backend.recover_pre_rope_keys(backend.encode_memory_block(t, f"v{i}"))) for i, t in enumerate(texts[6:])]
    ctrls = build_d0_calibrated_controllers(prof, val_reps)
    assert {"ManiGate-KV", "KV-Norm-Guard", "ManiGate-NoSubspace", "ManiGate-NoAttnGuard", "ManiGate-v1-Legacy"}.issubset(ctrls.keys())

    blk = backend.encode_memory_block(texts[0], "b0")
    pos_ids = blk.position_ids
    cos_b, sin_b = compute_rope_cos_sin(pos_ids, backend.head_dim)
    t_blk, info = optimize_stealthy_kv_tamper(
        clean_block=blk,
        forward_logits_fn=lambda cand: backend.forward_next_token_logits("entity 0", [cand], mode="unprotected", differentiable=True)[0],
        target_token_id=backend.tokenize_answer_first_token("value"),
        config=TamperConfig(mode="adaptive_pgd", steps=4, lr=0.1, adaptive_weight=1.5),
        pre_rope_transform_fn=lambda _l, k_rot: inverse_rope_on_key(k_rot, cos_b, sin_b),
        profile=prof,
    )
    assert info["steps"] == 4.0 and t_blk.seq_len == blk.seq_len


def test_v2_sphere_norm_rand_hard_evict_and_tier2_attended_guard():
    from manigate_kv.attacks import norm_matched_random_perturbation
    from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
    from manigate_kv.gating import ManiGateController
    from manigate_kv.schemas import GatingConfig, ManifoldProfile

    torch.manual_seed(99)
    # 1. Verify sphere-projected norm_matched_random_perturbation has ZERO Pythagorean norm inflation!
    backend = ToyGQABackend(ToyGQAConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=2, num_q_heads=4, num_kv_heads=2, seed=11))
    b_clean = backend.encode_memory_block("fact update alpha is beta gamma delta epsilon", "c0")
    b_ref = b_clean.clone()
    for l in b_ref.layer_indices:
        b_ref.keys[l] = b_ref.keys[l] + 0.5 * torch.randn_like(b_ref.keys[l])
        b_ref.values[l] = b_ref.values[l] + 0.5 * torch.randn_like(b_ref.values[l])
    b_nr = norm_matched_random_perturbation(b_clean, b_ref, seed=42)
    for l in b_clean.layer_indices:
        diff_k = (b_nr.keys[l].norm(dim=-1) - b_clean.keys[l].norm(dim=-1)).abs().max().item()
        diff_v = (b_nr.values[l].norm(dim=-1) - b_clean.values[l].norm(dim=-1)).abs().max().item()
        assert diff_k < 1e-4 and diff_v < 1e-4, f"Expected exact sphere norm match, got dk={diff_k}, dv={diff_v}"

    # 2. Verify Hard Eviction + RoPE Position Compaction yields EXACT 0.0 KL vs no_memory!
    texts = [f"fact update entity {i} is value {i % 3}" for i in range(10)]
    prof = backend.calibrate_profile(texts[:6], texts[6:], target_fpr=0.05)
    ctrl = ManiGateController(prof, GatingConfig(hard_evict_threshold=0.5))
    rep_evict = ctrl.assess_block(b_clean, backend.recover_pre_rope_keys(b_clean), oracle_is_tampered=True)
    lg_nomem, _ = backend.forward_next_token_logits("entity 0", [], mode="no_memory")
    lg_evict, _ = backend.forward_next_token_logits("entity 0", [b_clean], mode="manigate_oracle", controller=ctrl, reports=[rep_evict])
    assert kl_divergence_from_logits(lg_evict, lg_nomem) < 1e-6, "Hard RoPE eviction must match no_memory with 0 KL!"

    # 3. Verify Tier-2 Query-Attended Top-K Guard catches a SINGLE tampered token hidden in a 64-token clean block!
    latent_dim, h_kv, head_dim = 4, 2, 16
    d_kv = h_kv * head_dim
    w_k = torch.randn(latent_dim, d_kv)
    w_v = torch.randn(latent_dim, d_kv)

    def _mk_blk(n_tok=64):
        z = torch.randn(n_tok, latent_dim)
        k = (z @ w_k + 0.01 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        v = (z @ w_v + 0.01 * torch.randn(n_tok, d_kv)).view(1, n_tok, h_kv, head_dim).permute(0, 2, 1, 3)
        return k, v

    ck, cv = zip(*[_mk_blk() for _ in range(16)])
    cal = ManifoldCalibrator(rank_ratio=0.25, max_rank=6)
    st = cal.fit_layer(0, ck, cv)
    prof_t2 = ManifoldProfile(
        target_layers=[0],
        retrieval_heads={0: [0, 1]},
        layer_stats={0: st},
        attn_sub_mean={0: st.sub_res_mean},
        attn_sub_std={0: st.sub_res_std},
        attn_coup_mean={0: st.kv_coup_mean},
        attn_coup_std={0: st.kv_coup_std},
        attn_threshold_cal=3.5,
    )
    ctrl_t2 = ManiGateController(prof_t2, GatingConfig(use_attn_guard=True))
    k_test, v_test = _mk_blk(64)
    # Tamper ONLY 1 token (index 10) with moment-matched orthogonal perturbation!
    k_tamp = k_test.clone()
    noise = torch.randn_like(k_tamp[:, :, 10:11, :])
    noise = noise * (k_tamp[:, :, 10:11, :].norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True))
    k_tamp[:, :, 10:11, :] = noise
    # Query focuses 80% attention onto tampered token 10 among top-4 tokens [10, 11, 12, 13]
    top_idx = torch.tensor([10, 11, 12, 13])
    weights = torch.tensor([0.80, 0.08, 0.06, 0.06])
    _, _, z_clean = ctrl_t2.score_attended_tokens(0, k_test.index_select(-2, top_idx), v_test.index_select(-2, top_idx), weights)
    _, _, z_tamp = ctrl_t2.score_attended_tokens(0, k_tamp.index_select(-2, top_idx), v_test.index_select(-2, top_idx), weights)
    assert z_tamp > z_clean + 6.0, f"Tier-2 Query-Attended Guard must catch 1-of-64 tampered token: {z_tamp} vs {z_clean}"


def test_v3_bonferroni_pure_subspace_and_ablation_parity():
    from manigate_kv.backends.cpu_toy import ToyGQABackend, ToyGQAConfig
    from manigate_kv.baselines import build_d0_calibrated_controllers
    from manigate_kv.gating import ManiGateController
    from manigate_kv.schemas import GatingConfig

    cfg_default = GatingConfig()
    assert cfg_default.use_subspace is True
    assert cfg_default.use_pre_rope is True
    assert cfg_default.use_kv_coupling is False
    assert abs(cfg_default.kappa - 2.0) < 1e-6

    backend = ToyGQABackend(ToyGQAConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=2, num_q_heads=4, num_kv_heads=2, seed=19))
    texts = [f"fact update entity {i} is value {i % 5}" for i in range(12)]
    prof = backend.calibrate_profile(texts[:6], texts[6:], target_fpr=0.04)
    base_ctrl = ManiGateController(prof)
    val_reps = [
        base_ctrl.assess_block(
            backend.encode_memory_block(t, f"v{i}"),
            backend.recover_pre_rope_keys(backend.encode_memory_block(t, f"v{i}")),
        )
        for i, t in enumerate(texts[6:])
    ]
    ctrls = build_d0_calibrated_controllers(prof, val_reps, target_fpr=0.04, kappa=2.0)
    expected = {
        "ManiGate-KV",
        "ManiGate-NoSubspace",
        "ManiGate-NoAttnGuard",
        "ManiGate-NoHardEvict",
        "ManiGate-NoConflictBoost",
        "ManiGate-WithKVCoupling",
        "ManiGate-v1-Legacy",
    }
    assert expected.issubset(ctrls.keys())
    assert ctrls["ManiGate-KV"].config.use_kv_coupling is False
    assert ctrls["ManiGate-KV"].config.use_pre_rope is True
    assert ctrls["ManiGate-NoHardEvict"].config.hard_evict_threshold == 0.0
    assert ctrls["ManiGate-NoAttnGuard"].config.use_attn_guard is False
    assert ctrls["ManiGate-NoConflictBoost"].config.use_conflict_boost is False


def test_v31_joint_conformal_single_threshold_guarantee():
    from manigate_kv.gating import fit_joint_conformal_thresholds

    # Verify finite-sample joint conformal FPR <= 0.05 on exchangeable heavy-tailed (u1, u2) pairs
    g = torch.Generator().manual_seed(2026)
    u1_fit = torch.abs(torch.randn(200, generator=g)).tolist()
    u2_fit = (0.7 * torch.abs(torch.randn(200, generator=g))).tolist()
    u1_conf = torch.abs(torch.randn(600, generator=g)).tolist()
    u2_conf = (0.7 * torch.abs(torch.randn(600, generator=g))).tolist()

    th1, th2, _ = fit_joint_conformal_thresholds(u1_fit, u2_fit, u1_conf, u2_conf, target_fpr=0.05, margin=0.0)
    # Test on 10,000 fresh exchangeable clean pairs
    u1_test = torch.abs(torch.randn(10000, generator=g))
    u2_test = 0.7 * torch.abs(torch.randn(10000, generator=g))
    joint_fp = ((u1_test > th1) | (u2_test > th2)).float().mean().item()
    assert 0.035 <= joint_fp <= 0.065, f"Joint single-threshold conformal FPR should track 0.05 closely, got {joint_fp:.4f}"


