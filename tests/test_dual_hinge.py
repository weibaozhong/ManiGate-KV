"""Unit tests for ManiGate-KV ManiGate-KV Dead-Zone Hinge Dual-Invariant Conformal Gate."""

from __future__ import annotations

import math

import numpy as np
import torch

from manigate_kv.gating import (
    ManiGateController,
    compute_geo_raw,
    fit_dual_hinge_conformal,
    focus_distraction_from_map,
    score_dual_hinge,
)
from manigate_kv.manifold import ManifoldCalibrator
from manigate_kv.schemas import GatingConfig, KVBlock, ManifoldProfile


def test_v4_branch_and_bound_early_exit_monotonicity():
    """Exact monotonicity: h_geo > q* MUST imply S_dual >= h_geo > q* for every focus_raw."""
    geo_med, geo_scale = 0.5, 0.8
    foc_tau, foc_scale, gamma = -0.82, 0.025, 3.0
    q_star = 1.65

    for geo_raw in [-1.0, 0.5, 1.82, 1.83, 3.0, 8.0]:
        for foc_raw in [-0.99, -0.85, -0.82, -0.75, -0.30]:
            s_dual, h_geo, h_focus = score_dual_hinge(
                geo_raw, foc_raw, geo_med, geo_scale, foc_tau, foc_scale, focus_gamma=gamma
            )
            assert h_geo >= 0.0 and h_focus >= 0.0
            assert s_dual + 1e-12 >= h_geo
            if h_geo > q_star:
                assert s_dual > q_star, "Branch-and-bound Tier-1 early eviction must never disagree with S_dual!"


def test_v4_dual_hinge_conformal_finite_sample_fpr_guarantee():
    """Monte Carlo check: P(S_dual > q*_{0.95}) <= 0.05 even with heavy-tailed right-skewed focus channel."""
    rng = np.random.default_rng(2026)
    alpha = 0.05
    n_trials = 300
    n_geo_fit = 40
    n_foc_fit = 20
    n_conf = 60
    n_test = 100

    total_fp = 0
    total_n = 0
    for _ in range(n_trials):
        # Asymmetric heavy-tailed synthetic clean distributions matching real LLM geo & focus channels
        geo_fit = rng.lognormal(mean=0.0, sigma=0.45, size=n_geo_fit).tolist()
        foc_fit = (-0.90 + rng.exponential(scale=0.03, size=n_foc_fit)).tolist()
        geo_conf = rng.lognormal(mean=0.0, sigma=0.45, size=n_conf).tolist()
        foc_conf = (-0.90 + rng.exponential(scale=0.03, size=n_conf)).tolist()

        gm, gs, ft, fs, q_star = fit_dual_hinge_conformal(
            geo_scale_fit=geo_fit,
            focus_fit=foc_fit,
            geo_conf=geo_conf,
            focus_conf=foc_conf,
            target_fpr=alpha,
            focus_gamma=3.0,
            margin=0.0,
        )
        geo_test = rng.lognormal(mean=0.0, sigma=0.45, size=n_test)
        foc_test = -0.90 + rng.exponential(scale=0.03, size=n_test)
        for g, f in zip(geo_test, foc_test):
            s_dual, _, _ = score_dual_hinge(float(g), float(f), gm, gs, ft, fs, focus_gamma=3.0)
            if s_dual > q_star:
                total_fp += 1
            total_n += 1

    emp_fpr = total_fp / float(total_n)
    # Exact split-conformal expectation is floor((n_conf+1)*alpha)/(n_conf+1) ~= 0.049 <= 0.05
    assert emp_fpr <= alpha + 0.01, f"Empirical FPR {emp_fpr:.4f} violated finite-sample conformal guarantee!"


def test_v4_head_spike_compensation_and_robust_manifold_parity():
    """Verify (1) ReLU(z_head - z_sub) catches single-head spikes with zero clean inflation,
    and (2) ManifoldCalibrator robust_stats + max_tokens parity produces finite, tight z-scores."""
    # 1. Head spike excess test
    assert compute_geo_raw(sub_z=1.0, head_sub_z=0.8, use_head_max=True, head_max_weight=0.5) == 1.0
    assert math.isclose(
        compute_geo_raw(sub_z=1.0, head_sub_z=4.0, use_head_max=True, head_max_weight=0.5),
        2.5,
        rel_tol=1e-6,
    )
    assert compute_geo_raw(sub_z=1.0, head_sub_z=4.0, use_head_max=False, head_max_weight=0.5) == 1.0

    # 2. Robust MAD + max_tokens=128 parity on synthetic multi-head KV blocks (S=256 > 128)
    torch.manual_seed(7)
    h_kv, h_dim = 4, 16
    d_kv = h_kv * h_dim
    # Low-rank clean manifold of rank 8
    u_true = torch.linalg.qr(torch.randn(d_kv, 8))[0]

    def _make_clean(seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn(seq_len, 8)
        k_flat = z @ u_true.T + 0.05 * torch.randn(seq_len, d_kv)
        v_flat = z @ u_true.T + 0.05 * torch.randn(seq_len, d_kv)
        return (
            k_flat.view(1, seq_len, h_kv, h_dim).permute(0, 2, 1, 3).contiguous(),
            v_flat.view(1, seq_len, h_kv, h_dim).permute(0, 2, 1, 3).contiguous(),
        )

    fit_k, fit_v = zip(*[_make_clean(200) for _ in range(12)])
    norm_k, norm_v = zip(*[_make_clean(220) for _ in range(12)])
    m_cal = ManifoldCalibrator(
        rank_ratio=0.25, max_rank=16, tail_top_frac=0.10, robust_stats=True, max_tokens=128
    )
    st = m_cal.fit_layer(0, fit_k, fit_v, norm_pre_rope_keys=norm_k, norm_values=norm_v)
    assert st.sub_res_std >= 1e-2
    assert (st.head_sub_std >= 1e-2).all()

    profile = ManifoldProfile(target_layers=[0], retrieval_heads={0: [0, 1]}, layer_stats={0: st})
    ctrl = ManiGateController(
        profile,
        GatingConfig(
            use_subspace=True,
            use_head_max=True,
            head_max_weight=0.5,
            use_dual_conformal=True,
            use_focus_guard=True,
            layer_agg_mode="mean_top2",
            tail_top_frac=0.10,
        ),
    )

    # Evaluate a clean long block vs a single-head off-manifold tampered block!
    ck, cv = _make_clean(220)
    tk, tv = ck.clone(), cv.clone()
    tk[:, 0, :, :] += 1.5 * torch.randn_like(tk[:, 0, :, :])  # attack ONLY head 0 out of 4!

    rep_clean = ctrl.assess_block(KVBlock("clean", {0: ck}, {0: cv}, is_roped=False), {0: ck}, salt_seed=11)
    rep_head_atk = ctrl.assess_block(KVBlock("atk", {0: tk}, {0: tv}, is_roped=False), {0: tk}, salt_seed=11)

    assert rep_head_atk.head_subspace_z > rep_head_atk.subspace_z, "Single-head attack must spike head_subspace_z above global subspace_z!"
    assert rep_head_atk.head_subspace_z > rep_clean.head_subspace_z + 5.0


def test_v4_focus_distraction_from_map():
    """Verify exact retrieval-head distraction readout."""
    fmap = {
        4: torch.tensor([0.90, 0.80, 0.10, 0.10]),
        8: torch.tensor([0.20, 0.70, 0.60, 0.20]),
    }
    ret_heads = {4: [0, 1], 8: [1, 2]}
    # Mean focus = (0.90 + 0.80 + 0.70 + 0.60) / 4 = 0.75 -> distraction = -0.75
    d = focus_distraction_from_map(fmap, ret_heads)
    assert math.isclose(d, -0.75, rel_tol=1e-6)


def test_v41_native_per_head_subspace_and_whitebox_gradients():
    """Verify ManiGate-KV.1 Native Per-Head Pre-RoPE Subspace catches sparse 1-head attacks cleanly
    with heterogeneous head variances AND supports exact white-box adaptive PGD gradients."""
    from manigate_kv.attacks import _differentiable_manifold_penalty

    torch.manual_seed(13)
    h_kv, h_dim, r_true = 8, 16, 4
    # Heterogeneous head variances: heads 0..6 high-variance (scale 5.0), head 7 low-variance retrieval head (scale 0.5)
    bases = [torch.linalg.qr(torch.randn(h_dim, r_true))[0] for _ in range(h_kv)]
    scales = [5.0] * 7 + [0.5]

    def _make_hetero_block(seq_len: int):
        ks, vs = [], []
        for h in range(h_kv):
            z = torch.randn(seq_len, r_true) * scales[h]
            noise = 0.05 * scales[h] * torch.randn(seq_len, h_dim)
            ks.append(z @ bases[h].T + noise)
            vs.append(z @ bases[h].T + noise)
        k_t = torch.stack(ks, dim=0).unsqueeze(0)  # [1, H_kv, S, D_h]
        v_t = torch.stack(vs, dim=0).unsqueeze(0)
        return k_t, v_t

    fit_k, fit_v = zip(*[_make_hetero_block(96) for _ in range(12)])
    norm_k, norm_v = zip(*[_make_hetero_block(96) for _ in range(12)])

    m_cal = ManifoldCalibrator(
        rank_ratio=0.25,
        max_rank=32,
        tail_top_frac=0.05,
        robust_stats=True,
        max_tokens=128,
        per_head_subspace=True,
    )
    st = m_cal.fit_layer(0, fit_k, fit_v, norm_pre_rope_keys=norm_k, norm_values=norm_v)
    assert st.head_k_basis is not None and st.head_k_basis.shape == (h_kv, h_dim, 4)
    assert st.native_head_sub_mean is not None and st.native_head_sub_std is not None

    prof = ManifoldProfile(
        target_layers=[0],
        retrieval_heads={0: [7]},
        layer_stats={0: st},
        use_per_head_subspace=True,
    )
    ph_ctrl = ManiGateController(
        prof,
        GatingConfig(
            use_subspace=True,
            use_per_head_subspace=True,
            use_head_max=False,
            use_dual_conformal=True,
            layer_agg_mode="mean_top2",
            tail_top_frac=0.05,
        ),
    )
    gl_ctrl = ManiGateController(
        prof,
        GatingConfig(
            use_subspace=True,
            use_per_head_subspace=False,
            use_head_max=False,
            use_dual_conformal=True,
            layer_agg_mode="mean_top2",
            tail_top_frac=0.05,
        ),
    )

    ck, cv = _make_hetero_block(96)
    tk, tv = ck.clone(), cv.clone()
    # Stealthy off-manifold perturbation ONLY on low-variance retrieval head 7!
    tk[:, 7, -6:, :] += 0.4 * torch.randn_like(tk[:, 7, -6:, :])

    ph_clean = ph_ctrl.assess_block(KVBlock("cl", {0: ck}, {0: cv}, is_roped=False), {0: ck}, salt_seed=5)
    ph_atk = ph_ctrl.assess_block(KVBlock("ak", {0: tk}, {0: tv}, is_roped=False), {0: tk}, salt_seed=5)
    gl_clean = gl_ctrl.assess_block(KVBlock("cl", {0: ck}, {0: cv}, is_roped=False), {0: ck}, salt_seed=5)
    gl_atk = gl_ctrl.assess_block(KVBlock("ak", {0: tk}, {0: tv}, is_roped=False), {0: tk}, salt_seed=5)

    ph_gap = ph_atk.subspace_z - ph_clean.subspace_z
    gl_gap = gl_atk.subspace_z - gl_clean.subspace_z
    assert ph_gap > 2.0, f"Per-head subspace missed low-variance head hijack: ph_gap={ph_gap:.2f}"
    assert ph_gap > max(gl_gap, 0.05) * 5.0, (
        f"Per-head subspace should strongly beat global SVD on heterogeneous heads: {ph_gap:.2f} vs {gl_gap:.2f}"
    )

    # Verify exact white-box adaptive PGD gradients flow through per-head subspaces
    k_leaf = tk.detach().clone().requires_grad_(True)
    v_leaf = tv.detach().clone().requires_grad_(True)
    pen = _differentiable_manifold_penalty(prof, {0: k_leaf}, {0: v_leaf}, [0])
    pen.backward()
    assert k_leaf.grad is not None and float(k_leaf.grad.abs().sum().item()) > 0.0
    assert v_leaf.grad is not None and float(v_leaf.grad.abs().sum().item()) > 0.0


def test_jphl_coupled_cross_head_and_whitebox_grad() -> None:
    """JPHL (Coupled Joint Pre-RoPE -> Head-Localized Residual, w=1.0) must beat BOTH GlobalNorm and IndepPerHead."""
    from manigate_kv.attacks import _differentiable_manifold_penalty

    torch.manual_seed(91)
    h_kv, h_dim, d_shared = 8, 16, 6
    # Shared residual stream x_t -> coupled projections W_K,h x_t across all 8 heads (like real GQA LLM!)
    # Heads 0..6 high energy (scale 4.0), head 7 low energy (scale 0.6)
    scales = [4.0] * 7 + [0.6]
    wk_heads = [torch.randn(d_shared, h_dim) * scales[h] for h in range(h_kv)]
    wv_heads = [torch.randn(d_shared, h_dim) * scales[h] for h in range(h_kv)]

    def _make_coupled_block(seq_len: int):
        x = torch.randn(seq_len, d_shared)
        ks = [x @ wk_heads[h] + 0.04 * scales[h] * torch.randn(seq_len, h_dim) for h in range(h_kv)]
        vs = [x @ wv_heads[h] + 0.04 * scales[h] * torch.randn(seq_len, h_dim) for h in range(h_kv)]
        return torch.stack(ks, dim=0).unsqueeze(0), torch.stack(vs, dim=0).unsqueeze(0)

    fit_k, fit_v = zip(*[_make_coupled_block(96) for _ in range(14)])
    norm_k, norm_v = zip(*[_make_coupled_block(96) for _ in range(14)])

    m_cal = ManifoldCalibrator(
        rank_ratio=0.125,
        max_rank=12,
        tail_top_frac=0.10,
        robust_stats=True,
        max_tokens=128,
        per_head_subspace=True,
    )
    st = m_cal.fit_layer(0, fit_k, fit_v, norm_pre_rope_keys=norm_k, norm_values=norm_v)
    prof_jphl = ManifoldProfile(target_layers=[0], retrieval_heads={0: [7]}, layer_stats={0: st}, use_per_head_subspace=False)
    prof_ph = ManifoldProfile(target_layers=[0], retrieval_heads={0: [7]}, layer_stats={0: st}, use_per_head_subspace=True)

    jphl_ctrl = ManiGateController(
        prof_jphl,
        GatingConfig(use_subspace=True, use_head_max=True, head_max_weight=1.0, use_dual_conformal=True, layer_agg_mode="mean_top2", tail_top_frac=0.10),
    )
    ph_ctrl = ManiGateController(
        prof_ph,
        GatingConfig(use_subspace=True, use_per_head_subspace=True, use_head_max=False, use_dual_conformal=True, layer_agg_mode="mean_top2", tail_top_frac=0.10),
    )

    ck, cv = _make_coupled_block(96)
    # Cross-head decoupling attack on low-energy head 7: stays INSIDE head 7's own span (W_K,7 x_fake)
    # but breaks cross-head coupling with heads 0..6 (x_fake != x_true)!
    tk, tv = ck.clone(), cv.clone()
    x_fake = torch.randn(10, d_shared) * 1.5
    tk[0, 7, -10:, :] = x_fake @ wk_heads[7]
    tv[0, 7, -10:, :] = x_fake @ wv_heads[7]

    rep_cl = jphl_ctrl.assess_block(KVBlock("cl", {0: ck}, {0: cv}, is_roped=False), {0: ck}, salt_seed=7)
    rep_ak = jphl_ctrl.assess_block(KVBlock("ak", {0: tk}, {0: tv}, is_roped=False), {0: tk}, salt_seed=7)
    ph_cl = ph_ctrl.assess_block(KVBlock("cl", {0: ck}, {0: cv}, is_roped=False), {0: ck}, salt_seed=7)
    ph_ak = ph_ctrl.assess_block(KVBlock("ak", {0: tk}, {0: tv}, is_roped=False), {0: tk}, salt_seed=7)

    jphl_gap = compute_geo_raw(rep_ak.subspace_z, rep_ak.head_subspace_z, True, 1.0) - compute_geo_raw(
        rep_cl.subspace_z, rep_cl.head_subspace_z, True, 1.0
    )
    global_gap = rep_ak.subspace_z - rep_cl.subspace_z
    indep_ph_gap = ph_ak.subspace_z - ph_cl.subspace_z

    assert jphl_gap > 3.0, f"JPHL missed cross-head decoupled low-energy hijack: {jphl_gap:.2f}"
    assert jphl_gap > max(global_gap, 0.1) * 3.0, f"JPHL ({jphl_gap:.2f}) must beat GlobalNorm ({global_gap:.2f})"
    assert jphl_gap > max(indep_ph_gap, 0.1) * 3.0, f"JPHL ({jphl_gap:.2f}) must beat IndepPerHead ({indep_ph_gap:.2f})"

    # Verify honest JPHL white-box adaptive PGD gradients flow cleanly through coupled per-head residuals
    k_leaf = tk.detach().clone().requires_grad_(True)
    v_leaf = tv.detach().clone().requires_grad_(True)
    pen = _differentiable_manifold_penalty(prof_jphl, {0: k_leaf}, {0: v_leaf}, [0])
    pen.backward()
    assert k_leaf.grad is not None and float(k_leaf.grad.abs().sum().item()) > 0.0
    assert v_leaf.grad is not None and float(v_leaf.grad.abs().sum().item()) > 0.0
