import math
import pytest
import torch
from manigate_kv.gating import layer_support, score_dual_hinge
from manigate_kv.schemas import BlockTrustReport, ManifoldProfile
from manigate_kv.scoring import aggregate_reports
from scripts.calibration import split_pool, SIZES
from scripts.evaluate import build_controllers, _dual_score_for_ctrl


def report(sub, head, support=1.):
    return BlockTrustReport('x',sub,0.,0.,0.,0.,1.,head_subspace_z=head,head_support=support)


def test_layer_evidence_and_sparse_spike_floor():
    assert layer_support(torch.zeros(4)).item() == 0
    assert layer_support(torch.ones(4)).item() == 1
    sparse = layer_support(torch.tensor([10.,0.,0.,0.])).item()
    assert sparse == .25
    assert aggregate_reports([report(1.,5.,sparse)],True).head_subspace_z == 3.5
    assert aggregate_reports([report(1.,5.,sparse)],False).head_subspace_z == 5.
    assert aggregate_reports([report(1.,5.)],True).head_subspace_z == 5.


def test_median_resists_outlier():
    views = [report(1.,2.),report(1.,2.),report(30.,50.)]
    out = aggregate_reports(views,True)
    assert (out.subspace_z,out.head_subspace_z) == (1.,2.)
    assert views[-1].head_subspace_z == 50.


def test_focus_bound_and_ablations():
    for geo in (0., .2, 1., 20.):
        args = (geo, .5, 0.,1.,0.,1.)
        score,g,f = score_dual_hinge(*args, conditional_focus=True)
        base = score_dual_hinge(*args)[0]
        assert g <= score <= base
        assert (score < base) == (geo < 1)
        assert score_dual_hinge(*args,use_focus=False,conditional_focus=True)[0] == g
        assert score_dual_hinge(*args,use_geo=False,conditional_focus=True)[0] == 1.5


def test_independent_reproducible_splits():
    rows = [(i,str(i),[str(i),str(i)+' cf']) for i in range(700)]
    a = split_pool(rows,42,SIZES)
    assert a == split_pool(rows,42,SIZES) and a != split_pool(rows,43,SIZES)
    assert {k:len(group) for k,group in a.items()} == SIZES
    assert len({row[0] for group in a.values() for row in group}) == sum(SIZES.values())
    with pytest.raises(ValueError):
        split_pool(rows[:30],42,SIZES)


def test_threshold_matches_runtime_and_variants():
    p = ManifoldProfile([],{}, {})
    norm = [report(i/20,i/10) for i in range(128)]
    val = [report(i%9/2,i%13/2) for i in range(260)]
    focus = [-.9]*80 + [-.9+(i%15)*.005 for i in range(180)]
    no_boost = [-.8]*80 + [-.8+(i%15)*.025 for i in range(180)]
    def build(k):
        return build_controllers(p,norm,val,focus,p,norm,val,focus,
            kappa=1.,focus_count=k,noboost_focus=no_boost,conditional_focus=True)
    ctrls = build(80)
    assert len({id(c.profile) for c in ctrls.values()}) == len(ctrls)
    for name,c in ctrls.items():
        fv = no_boost if name == 'ManiGate-NoConflictBoost' else focus
        scores = [_dual_score_for_ctrl(c,r,f) for r,f in zip(val[80:],fv[80:])]
        q = sorted(scores)[math.ceil(.95*181)-1]+.02
        assert c.profile.dual_threshold_cal == pytest.approx(q)
    assert ctrls['ManiGate-NoConflictBoost'].profile.dual_threshold_cal != ctrls['ManiGate-KV'].profile.dual_threshold_cal
    with pytest.raises(ValueError):
        build(250)
