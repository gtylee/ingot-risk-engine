"""One public exposure request, equal budgets and measure-independent sampling."""
from dataclasses import replace
from math import exp

import numpy as np
import pytest

from examples.native_exposure_sampling import exposure_request
from ingot import (
    CVA, DVA, EPE, ENE, PFE, DigitalCV, NominalMonteCarlo,
    DefensiveImportanceSampling, Portfolio, run,
)
from ingot.exposure.weighted_estimation import defensive_draws, normal_ramp_mean, estimate_pfe, isotonic_decreasing


def test_public_exposure_request_counts_one_shared_pilot_and_production_cube(monkeypatch):
    import ingot.native_exposure_sampling as module
    actual=module._exact_marks
    calls=[]

    def watched(*args, **kwargs):
        calls.append(len(args[3]))
        return actual(*args, **kwargs)

    monkeypatch.setattr(module, "_exact_marks", watched)
    req=exposure_request(measures=(EPE(),ENE(),PFE(quantile=.99),PFE(quantile=.99,method=DigitalCV()),CVA(),DVA()))
    result=run(req)
    assert calls==[128,384]
    receipt=result.sampling
    assert receipt.requested_paths==receipt.total_valued_paths==512
    assert receipt.path_ids==tuple(range(128,512))
    assert result.raw_cube.path_ids==result.simulation.path_ids==receipt.path_ids
    assert receipt.status=="defensive_importance"
    assert receipt.anchor_date in req.observation_dates[1:]
    w=np.array(receipt.likelihood_weights)
    assert np.all((w>0)&(w<=2))
    assert receipt.effective_sample_size==pytest.approx(w.sum()**2/(w@w))
    assert receipt.mean_likelihood_weight==pytest.approx(w.mean())
    profile=result.by_netting_set["legal-netting-set"]
    marks=np.asarray(result.raw_cube.marks)[0].T
    ix=[result.raw_cube.dates.index(day) for day in result.observation_dates]
    epe=np.maximum(marks,0.)@w/len(w)
    ene=np.maximum(-marks,0.)@w/len(w)
    epe[0],ene[0]=max(marks[0,0],0.),max(-marks[0,0],0.)
    np.testing.assert_allclose(profile.epe,epe[ix],rtol=0,atol=1e-9)
    np.testing.assert_allclose(profile.ene,ene[ix],rtol=0,atol=1e-9)
    # Independently integrate static credit over every effective grid event.
    num=result.simulation.numeraires[req.context.base_currency]
    cp=np.array([exp(-.025*(d-req.context.asof).days/365) for d in result.raw_cube.dates])
    own=np.array([exp(-.02*(d-req.context.asof).days/365) for d in result.raw_cube.dates])
    assert profile.cva==pytest.approx(.6*((np.maximum(marks,0.)/num)@w/len(w))[1:]@(-np.diff(cp)),abs=1e-9)
    assert profile.dva==pytest.approx(.6*((np.maximum(-marks,0.)/num)@w/len(w))[1:]@(-np.diff(own)),abs=1e-9)
    assert profile.pfe[0].values[0]==profile.epe[0]
    assert all(d.status=="digital_crossfit" for d in profile.pfe[1].diagnostics[1:-1])
    assert profile.pfe[0].values[-1]==profile.pfe[1].values[-1]==0.


def test_sampling_is_independent_of_metrics_and_default_nominal():
    original=exposure_request()
    a=run(original)
    b=run(replace(original,measures=(EPE(),),credit=None))
    assert a.sampling==b.sampling
    assert a.simulation.identity==b.simulation.identity
    np.testing.assert_array_equal(np.asarray(a.raw_cube.marks),np.asarray(b.raw_cube.marks))
    assert a.by_netting_set["legal-netting-set"].epe==b.by_netting_set["legal-netting-set"].epe
    default=replace(original,sampling=NominalMonteCarlo(),measures=(PFE(quantile=.99),),credit=None)
    c=run(default)
    assert c.sampling.pilot_paths==0 and c.sampling.production_paths==512
    assert set(c.sampling.likelihood_weights)=={1.}
    assert c.sampling.status=="nominal"
    # Existing default still has the ordinary reference Sobol identity.
    legacy=run(default.analytics_request(path_count=512))
    assert legacy.simulation.identity!=c.simulation.identity


def test_netting_and_degenerate_pilot_fallback_have_no_extra_paths():
    req=exposure_request()
    swap=req.portfolio.trades[0]
    offset=replace(swap,trade_id="offset",legs=tuple(replace(leg,payer=not leg.payer) for leg in swap.legs))
    result=run(replace(req,portfolio=Portfolio(trades=(swap,offset))))
    assert result.sampling.status=="nominal_after_degenerate_pilot"
    assert result.sampling.total_valued_paths==512
    assert result.sampling.production_paths==384
    assert result.sampling.nominal_weight==1.
    report=result.by_netting_set["legal-netting-set"]
    assert all(v==0. for v in (*report.epe,*report.ene,*report.pfe[0].values,report.cva,report.dva))


def test_budget_validations_and_ess_failure_without_rerunning():
    req=exposure_request()
    with pytest.raises(ValueError,match="total budget"):
        replace(req,paths=128)
    with pytest.raises(ValueError,match="static credit"):
        replace(req,credit=None)
    with pytest.raises(ArithmeticError,match="budget not rerun"):
        run(replace(req,sampling=replace(req.sampling,minimum_ess_fraction=.999)))
    with pytest.raises(ValueError,match="future requested"):
        run(replace(req,sampling=replace(req.sampling,anchor_date=req.context.asof)))
    with pytest.raises(ValueError,match="legal netting"):
        run(replace(req,sampling=replace(req.sampling,anchor_netting_set="invalid")))


def test_likelihood_and_known_control_mean_under_nominal_law():
    rng=np.random.default_rng(42)
    shift=np.array([2.,1.,0.])
    z,w=defensive_draws(rng,300_000,shift,.5)
    expected=1/(.5+.5*np.exp(z@shift-.5*shift@shift))
    np.testing.assert_allclose(w,expected,rtol=2e-15,atol=1e-15)
    assert np.mean(w)==pytest.approx(1.,abs=.008)
    assert np.mean(z[:,0]*w)==pytest.approx(0.,abs=.008)
    k=2.326347874
    h=np.clip((z[:,0]-k+.25)/.5,0.,1.)
    assert np.mean(w*h)==pytest.approx(normal_ramp_mean(k,.25),abs=.0003)
    repaired=isotonic_decreasing(np.array([1.,.2,.4,.1,-.1]))
    np.testing.assert_allclose(repaired,[1.,.3,.3,.1,0.])
    value,diagnostic=estimate_pfe(np.full(64,-5.),np.zeros((64,2)),np.ones(64),.99,DigitalCV())
    assert value==0. and diagnostic.status=="constant_sample"
