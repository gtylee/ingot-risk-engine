"""Generic Gaussian FX calibration tests and source-adapter boundary checks."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.model_inputs.minimal_setup_fx import (
    resolve_minimal_setup_fx_calibration_input,
)
from ingot.adapters.model_inputs.minimal_setup import MinimalSetupRunModelContext
from ingot.adapters.source_binding import bind_source_file
from ingot.calibration.minimal_setup.fx_fit import (
    FxCalibrationInput,
    FxOptionMarketTarget,
    bootstrap_gaussian_fx_sigmas,
    fit_gaussian_fx_calibration,
    gaussian_fx_option_price,
)
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.curve_views import ContinuousCurveView
from ingot.simulation.domestic_transition import DomesticGaussianSpec
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import effective_alpha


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


def targets_for(domestic, foreign, domestic_curve, foreign_curve,
                sigmas=(.09,.11,.13), count=3):
    dates = tuple(ASOF + timedelta(days=365 * (i + 1)) for i in range(count))
    times = tuple((day - ASOF).days / 365. for day in dates)
    spot = 1.23
    strikes = tuple(spot * foreign_curve.discount(t) / domestic_curve.discount(t)
                    for t in times)
    spec = DomesticGaussianSpec(domestic, foreign, domestic_curve, foreign_curve,
        times[:-1], tuple(sigmas[:count]), CORRELATION)
    return tuple(FxOptionMarketTarget(day, spot, strike,
        gaussian_fx_option_price(spec, time, spot, strike)[0], f"T{i+1}", strike)
        for i, (day, time, strike) in enumerate(zip(dates, times, strikes, strict=True)))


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
    domestic, foreign = rates()
    d, f = curve(.02,"domestic"), curve(.025,"foreign")
    targets = targets_for(domestic, foreign, d, f)
    times, sigmas, repriced = bootstrap_gaussian_fx_sigmas(
        targets, ASOF, "ACT/365F", domestic, foreign, d, f, CORRELATION,
        max_sigma=.4,
    )
    assert max(abs(a-b) for a,b in zip(sigmas,(.09,.11,.13),strict=True)) < 1e-8
    assert max(abs(p[0]-t.target_price) for p,t in zip(repriced,targets,strict=True)) < 1e-10
    with pytest.raises(ValueError, match="unbracketed"):
        bootstrap_gaussian_fx_sigmas((replace(targets[0],target_price=2.),),
            ASOF, "ACT/365F", domestic, foreign, d, f, CORRELATION, max_sigma=.2)
    with pytest.raises(ValueError, match="positive semidefinite"):
        DomesticGaussianSpec(domestic,foreign,d,f,(),(.1,),
            ((1.,1.2,0.),(1.2,1.,0.),(0.,0.,1.)))


@pytest.mark.parametrize("field,value", [
    ("spot", float("nan")), ("strike", float("inf")),
    ("target_price", float("nan")), ("target_price", -1.),
    ("expected_forward", float("inf")),
])
def test_nonfinite_or_invalid_market_target_is_rejected(field, value):
    values = dict(expiry=ASOF + timedelta(days=365), spot=1.2, strike=1.1,
                  target_price=.01, quote_id="test")
    values[field] = value
    with pytest.raises(ValueError):
        FxOptionMarketTarget(**values)


def test_nonfinite_model_price_is_rejected(monkeypatch):
    target = FxOptionMarketTarget(ASOF + timedelta(days=365), 1.2, 1.1, .01, "1Y")
    domestic, foreign = rates()
    monkeypatch.setattr("ingot.calibration.minimal_setup.fx_fit.gaussian_fx_option_price",
                        lambda *args, **kwargs: (float("nan"),) * 4)
    with pytest.raises(ArithmeticError, match="nonfinite FX model price"):
        bootstrap_gaussian_fx_sigmas((target,), ASOF, "ACT/365F", domestic, foreign,
            curve(.02,"domestic"), curve(.025,"foreign"), CORRELATION, max_sigma=.4)


def test_fit_result_has_repriced_market_and_rate_forward():
    domestic, foreign = rates()
    d, f = curve(.02,"domestic"), curve(.025,"foreign")
    targets = targets_for(domestic, foreign, d, f)
    inputs = FxCalibrationInput(ASOF, "ACT/365F", targets, CORRELATION,
        (("simulation.xml", "a"*64),),
        (("domestic", source_curve_digest(d)), ("foreign", source_curve_digest(f))))
    fit = fit_gaussian_fx_calibration(inputs, domestic, foreign, d, f, max_sigma=.4)
    assert max(map(abs, fit.price_residuals)) < 1e-10
    assert max(map(abs, fit.discount_errors)) < 1e-12
    assert max(map(abs, fit.forward_errors)) < 1e-12
    assert fit.sigma_values == pytest.approx((.09,.11,.13), abs=1e-8)
    with pytest.raises(ValueError, match="curve provenance"):
        fit_gaussian_fx_calibration(inputs, domestic, foreign, curve(.021,"wrong"), f,
                                    max_sigma=.4)


def _source_context(path, *, omit_pair=None,
                    currency_order=("USD", "CAD", "JPY")):
    rows = [
        ('IR:USD', 'IR:JPY', '.25'),
        ('IR:USD', 'FX:JPYUSD', '.20'),
        ('IR:JPY', 'FX:JPYUSD', '-.10'),
    ]
    xml_rows = "".join(
        f'<Correlation factor1="{left}" factor2="{right}">{value}</Correlation>'
        for left,right,value in rows if omit_pair != frozenset((left,right))
    )
    currency_xml = "".join(f"<Currency>{currency}</Currency>"
                            for currency in currency_order)
    fx_xml = "".join(
        f'<CrossCcyLGM foreignCcy="{foreign}"><DomesticCcy>USD</DomesticCcy></CrossCcyLGM>'
        for foreign in currency_order[1:])
    source = path / "simulation.xml"
    source.write_text(f"""<Simulation>
      <Parameters><Scenario>Simple</Scenario><Calendar>{','.join(currency_order)}</Calendar>
        <Grid>3,6M</Grid><Sequence>SobolBrownianBridge</Sequence><Seed>7</Seed>
        <Samples>16</Samples></Parameters>
      <CrossAssetModel><DomesticCcy>USD</DomesticCcy><Currencies>
        {currency_xml}
      </Currencies><BootstrapTolerance>0.0001</BootstrapTolerance>
      <InterestRateModels><LGM ccy="DEFAULT"><Volatility><InitialValue>0.01</InitialValue>
      </Volatility></LGM></InterestRateModels><ForeignExchangeModels>{fx_xml}
      </ForeignExchangeModels><InstantaneousCorrelations>{xml_rows}</InstantaneousCorrelations>
      </CrossAssetModel></Simulation>""")
    bound = bind_source_file(source, "simulation.xml")
    return MinimalSetupRunModelContext(bound)


def _source_closure(model_context):
    targets = (SimpleNamespace(expiry=ASOF+timedelta(days=365), tenor="1Y",
        gbpeur_spot=1.2, strike_atmf=1.18, target_eur_per_gbp=.02,
        date_forward=1.19, helper_forward=1.19),)
    return SimpleNamespace(asof=ASOF, targets=targets,
        source_hashes=(("simulation.xml", model_context.source_simulation_sha256),))


def test_source_adapter_maps_factor_permutation_and_rejects_missing_config(tmp_path):
    context = _source_context(tmp_path, currency_order=("USD", "JPY", "CAD"))
    assert context.factor_order == (
        "IR:USD", "IR:JPY", "IR:CAD", "FX:JPYUSD", "FX:CADUSD")
    closure = _source_closure(context)
    resolved = resolve_minimal_setup_fx_calibration_input(
        context, closure, domestic_rate_factor="IR:JPY",
        foreign_rate_factor="IR:USD", fx_factor="FX:JPYUSD",
        model_day_counter="ACT/365F", domestic_curve_digest="b"*64,
        foreign_curve_digest="c"*64,
    )
    assert resolved.correlation == ((1., .25, -.10), (.25, 1., .20), (-.10, .20, 1.))
    assert resolved.targets[0].target_price == .02
    assert resolved.targets[0].expected_forward == 1.19
    assert resolved.targets[0].call is False
    reordered = resolve_minimal_setup_fx_calibration_input(
        context, closure, domestic_rate_factor="IR:USD",
        foreign_rate_factor="IR:JPY", fx_factor="FX:JPYUSD",
        model_day_counter="ACT/365F", domestic_curve_digest="b"*64,
        foreign_curve_digest="c"*64,
    )
    assert reordered.correlation == ((1., .25, .20), (.25, 1., -.10), (.20, -.10, 1.))

    incomplete = _source_context(
        tmp_path, omit_pair=frozenset(("IR:USD", "FX:JPYUSD")))
    closure = _source_closure(incomplete)
    with pytest.raises(ValueError, match="explicitly configure each selected factor pair"):
        resolve_minimal_setup_fx_calibration_input(
            incomplete, closure, domestic_rate_factor="IR:JPY",
            foreign_rate_factor="IR:USD", fx_factor="FX:JPYUSD",
            model_day_counter="ACT/365F", domestic_curve_digest="b"*64,
            foreign_curve_digest="c"*64,
        )


def test_fit_integrals_reuse_is_exact_bounded_and_per_fit(monkeypatch):
    import importlib
    from ingot.simulation.domestic_transition import GaussianRateIntegralMemo

    kernel = importlib.import_module("ingot.calibration.minimal_setup.fx_fit")
    domestic, foreign = rates()
    # Nonconstant/zero/negative kappa, distinct loading scales and shifts.
    domestic = replace(domestic, kappa_times=(.6,), kappa_values=(0., -.03),
                       shift=.17, scaling=1.2)
    foreign = replace(foreign, kappa_times=(.4, 1.8), kappa_values=(.04, .02, 0.),
                      shift=-.25, scaling=.7)
    d, f = curve(.02, "domestic"), curve(.025, "foreign")
    targets = targets_for(domestic, foreign, d, f)
    inputs = FxCalibrationInput(ASOF, "ACT/365F", targets, CORRELATION,
        (("simulation.xml", "b"*64),),
        (("domestic", source_curve_digest(d)), ("foreign", source_curve_digest(f))))

    def fit():
        return fit_gaussian_fx_calibration(inputs, domestic, foreign, d, f, max_sigma=.4)

    # The same bootstrap/solver on the exact scalar kernels without memoization.
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "GaussianRateIntegralMemo", lambda: None)
        baseline = fit()

    memos = []
    def fresh_memo():
        memo = GaussianRateIntegralMemo()
        assert memo.d.cache_info().currsize == memo.dd.cache_info().currsize == 0
        memos.append(memo)
        return memo

    monkeypatch.setattr(kernel, "GaussianRateIntegralMemo", fresh_memo)
    assert fit() == baseline
    assert fit() == baseline
    assert len(memos) == 2 and memos[0] is not memos[1]
    for memo in memos:
        for integral in (memo.d, memo.dd):
            stats = integral.cache_info()
            assert 0 < stats.currsize <= stats.maxsize == 16_384
            assert stats.hits > 10*stats.misses
