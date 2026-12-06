from dataclasses import replace
from datetime import date
from math import exp, inf, nan, sqrt
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.calibration.minimal_setup.fx_fit import (bootstrap_gaussian_fx_sigmas,
    gaussian_fx_option_price)
import ingot.calibration.minimal_setup.fx_fit as fx_fit_module
from ingot.curve_views import ContinuousCurveView
from ingot.adapters.market_inputs.minimal_setup_fx_vol import build_minimal_setup_eurgbp_fx_vol
from ingot.simulation.domestic_transition import DomesticGaussianSpec
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha


ENGINE = Path("/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input")
GBP_PIN = Path("/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input")
ASOF = date(2016, 2, 5)
CORRELATION = ((1., .3, 0.), (.3, 1., 0.), (0., 0., 1.))


def curve(rate, name):
    return ContinuousCurveView(ASOF, "ACT/365F", "FlatForward", 20., name,
        lambda day: (day-ASOF).days/365., lambda time: exp(-rate*time),
        ((0.,1.), (20.,exp(-20*rate))))


def rates():
    domestic = LGMParams((1.3,), (.008,.012), (), (.03,),
        model_reference_date=ASOF, model_day_counter="ACT/365F")
    foreign = LGMParams((.7,2.5), (.009,.007,.011), (), (.04,),
        model_reference_date=ASOF, model_day_counter="ACT/365F")
    return domestic, foreign


def test_discounted_joint_gaussian_price_and_independent_variance():
    domestic, foreign = rates()
    d, f = curve(.02,"domestic"), curve(.025,"foreign")
    spec = DomesticGaussianSpec(domestic, foreign, d, f,
        (1.,2.), (.1,.12,.11), CORRELATION)
    expiry, spot = 3.01, 1.23
    strike = spot*f.discount(expiry)/d.discount(expiry)
    price, variance, discount, forward = gaussian_fx_option_price(spec,expiry,spot,strike)
    assert discount == pytest.approx(d.discount(expiry), abs=1e-12)
    assert forward == pytest.approx(strike, abs=1e-12)
    independent = ql.blackFormula(ql.Option.Call,strike,forward,sqrt(variance),discount)
    assert price == pytest.approx(independent, abs=1e-12)
    models = LGM1F(domestic), LGM1F(foreign)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    total = 0.
    edges = sorted({0.,expiry,*domestic.alpha_times,*foreign.alpha_times,*spec.fx_times})
    corr = np.asarray(CORRELATION)
    for left,right in zip(edges,edges[1:]):
        if right > expiry:
            continue
        for u, w in zip((left+right)/2+(right-left)*nodes/2,weights):
            vol = spec.fx_values[np.searchsorted(spec.fx_times,u,side="right")]
            k = np.array((effective_alpha(domestic,u)*(models[0].H(expiry)-models[0].H(u)),
                          -effective_alpha(foreign,u)*(models[1].H(expiry)-models[1].H(u)),vol))
            total += (right-left)/2*w*float(k@corr@k)
    assert variance == pytest.approx(total, rel=1e-11, abs=1e-13)


def test_synthetic_three_bucket_sigma_recovery_and_fail_closed():
    source = build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN)
    targets = source.targets[:3]
    domestic, foreign = rates()
    d, f = curve(.02,"domestic"), curve(.025,"foreign")
    times = tuple((t.expiry-ASOF).days/365. for t in targets)
    expected = (.09,.11,.13)
    spec = DomesticGaussianSpec(domestic,foreign,d,f,times[:-1],expected,CORRELATION)
    synthetic = tuple(replace(t, target_eur_per_gbp=gaussian_fx_option_price(
        spec,time,t.gbpeur_spot,t.strike_atmf)[0]) for t,time in zip(targets,times))
    actual_times, recovered, repriced = bootstrap_gaussian_fx_sigmas(
        synthetic,ASOF,domestic,foreign,d,f,CORRELATION,max_sigma=.4)
    assert actual_times == times
    assert max(abs(a-b) for a,b in zip(recovered,expected)) < 1e-8
    assert max(abs(p[0]-t.target_eur_per_gbp) for p,t in zip(repriced,synthetic)) < 1e-10
    with pytest.raises(ValueError, match="unbracketed"):
        bootstrap_gaussian_fx_sigmas((replace(targets[0],target_eur_per_gbp=2.),),
            ASOF,domestic,foreign,d,f,CORRELATION,max_sigma=.2)
    with pytest.raises(ValueError, match="positive semidefinite"):
        DomesticGaussianSpec(domestic,foreign,d,f,(),(.1,),
            ((1.,1.2,0.),(1.2,1.,0.),(0.,0.,1.)))


@pytest.mark.parametrize("field,value", [
    ("target_eur_per_gbp", nan), ("target_eur_per_gbp", inf),
    ("target_eur_per_gbp", -inf), ("gbpeur_spot", nan),
    ("strike_atmf", inf), ("date_forward", nan),
    ("helper_forward", inf), ("quoted_vol", nan),
    ("eur_time", inf), ("independent_eur_per_gbp", nan),
    ("residual_eur_per_gbp", inf),
])
def test_nonfinite_fx_target_fields_are_rejected(field, value):
    target = build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN).targets[0]
    domestic, foreign = rates()
    with pytest.raises(ValueError, match="nonfinite or invalid market inputs"):
        bootstrap_gaussian_fx_sigmas((replace(target, **{field: value}),), ASOF,
            domestic, foreign, curve(.02,"domestic"), curve(.025,"foreign"),
            CORRELATION, max_sigma=.4)


def test_nonfinite_model_price_is_rejected(monkeypatch):
    target = build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN).targets[0]
    domestic, foreign = rates()
    monkeypatch.setattr(fx_fit_module, "gaussian_fx_option_price",
                        lambda *args, **kwargs: (nan, nan, nan, nan))
    with pytest.raises(ArithmeticError, match="nonfinite FX model price"):
        bootstrap_gaussian_fx_sigmas((target,), ASOF, domestic, foreign,
            curve(.02,"domestic"), curve(.025,"foreign"), CORRELATION,
            max_sigma=.4)


def test_nonfinite_final_diagnostic_is_rejected(monkeypatch):
    target = build_minimal_setup_eurgbp_fx_vol(ENGINE, GBP_PIN).targets[0]
    domestic, foreign = rates()
    calls = 0
    def fake_price(*args, **kwargs):
        nonlocal calls
        calls += 1
        return ((target.target_eur_per_gbp, .01, .98, 1.2) if calls <= 50
                else (target.target_eur_per_gbp, nan, .98, 1.2))
    monkeypatch.setattr(fx_fit_module, "gaussian_fx_option_price", fake_price)
    with pytest.raises(ArithmeticError, match="nonfinite calibrated FX price or diagnostic"):
        bootstrap_gaussian_fx_sigmas((target,), ASOF, domestic, foreign,
            curve(.02,"domestic"), curve(.025,"foreign"), CORRELATION,
            max_sigma=.4)
