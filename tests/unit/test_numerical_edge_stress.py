"""Small, deterministic numerical stress gates; market-risk analytics excluded.

The negative-rate fixture mutates raw quotes/fixings only. Other cases use
explicit analytical references, not previously generated INGOT outputs.
"""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, floor, fsum, log
from pathlib import Path
import shutil

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import store_native_swap_cube
from ingot.conventions.daycounts import year_fraction
from ingot.curve_views import ContinuousCurveView
from ingot.exposure import (NettingAssignments, NumerairePaths, TradeMarkCube,
                            aggregate_exposures, aggregate_raw_exposures, deflate_marks)
from ingot.market import (NAMED_INDEX_FORWARD, build_model_clock_discount_views,
    build_model_clock_projection_view, build_raw_named_index_market,
    compile_cashflow_specs, evaluate_cashflows)
from ingot.pricing import price
from ingot.products import EuropeanSwaptionSpec, UnderlyingSwap, price_european_swaption
from ingot.products.capfloor import bachelier_optionlet_unit_value
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing import price_named_index_swap_paths
from ingot.simulation import LGMParams, MultiCcyLgmParams, SimulationConfig, SimulationGrid, simulate
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor, cross_asset_transition
from ingot.simulation.cross_asset_paths import _ore_exact_covariance_factor, simulate_cross_asset_paths
from ingot.simulation.sobol_bridge import SobolBridgeStream


RAW_SOURCE = Path(__file__).resolve().parents[1] / "fixtures/scenario_eur_swap/Input"
QUOTES = (("MM/RATE/EUR/2D/6M", "deposit", "6M"),
          ("FRA/RATE/EUR/6M/12M", "fra", "6x12"),
          ("IR_SWAP/RATE/EUR/2D/6M/2Y", "swap", "2Y"),
          ("IR_SWAP/RATE/EUR/2D/6M/7Y", "swap", "7Y"))
ASOF = date(2026, 1, 2)


def _mutate_quotes(path, values):
    rows = path.read_text().splitlines()
    replacements = iter(values)
    output = [" ".join(row.split()[:-1] + [str(next(replacements))])
              if row.strip() and not row.startswith("#") else row for row in rows]
    assert next(replacements, None) is None
    path.write_text("\n".join(output) + "\n")


def _negative_source(tmp_path):
    target = tmp_path / "Input"
    shutil.copytree(RAW_SOURCE, target)
    # Deliberately negative and non-flat: discount and Ibor projection must
    # not be conflated. Keep the original source cashflows and identities.
    _mutate_quotes(target / "market_20260105.txt", (-.02, -.015, -.01, -.005))
    _mutate_quotes(target / "ibor_projection_20260105.txt", (-.03, -.025, -.018, -.012))
    _mutate_quotes(target / "fixings_20260105.txt", (-.032, -.028))
    request = read_request(target / "ore.xml")
    market = build_source_bound_market(request, load_market_snapshot(request))
    market, boot = build_raw_named_index_market(market, "EUR-EURIBOR-6M",
        target / "ibor_projection_20260105.txt", QUOTES, projection_curve_id="EUR6M-PROJECTION")
    return request, market, boot


def test_negative_raw_market_and_zero_alpha_cashflow_parity_with_stubs(tmp_path):
    request, market, boot = _negative_source(tmp_path)
    asof = request.context.asof
    source = tuple(row for row in compile_cashflow_specs(request) if row.pay_date > asof)
    assert all(abs(row["residual"]) < 1e-12 for row in boot["diagnostics"])
    # One original source floating coupon, with two deliberate irregular
    # coupon-length variants. The index maturity/period stays unchanged;
    # these are kernel-level contractual stubs, not newly parsed XML terms.
    original = next(row for row in source if row.index and row.fixing_date > asof)
    short_end = original.accrual_end - timedelta(days=75)
    long_end = original.accrual_end + timedelta(days=55)
    stubs = tuple(replace(original, trade_id=label, accrual_end=end,
                   accrual=year_fraction(original.coupon_day_count, original.accrual_start, end),
                   pay_date=end + timedelta(days=7))
                  for label, end in (("short-stub", short_end), ("long-stub", long_end)))
    assert all(row.index_maturity_date != row.accrual_end for row in stubs)
    dates = {asof}
    for row in (*source, *stubs):
        dates.update(day for day in (row.fixing_date, row.accrual_start, row.accrual_end,
                    row.pay_date, row.index_value_date, row.index_maturity_date)
                    if day is not None and day >= asof)
    dates = tuple(sorted(dates))
    discount = build_model_clock_discount_views(market, ("EUR",), dates)["EUR"]
    projection = build_model_clock_projection_view(market, "EUR-EURIBOR-6M", dates)
    assert discount.discount_date(date(2027, 1, 5)) > 1
    grid = SimulationGrid(dates, tuple(discount.time_from_date(day) for day in dates), "ACT/365F")
    params = LGMParams.constant(0., .03, model_reference_date=asof,
        model_day_counter="ACT/365F", provenance="negative-curve-zero-alpha-stress")
    model = MultiCcyLgmParams({"EUR": params}, {}, ((1.,),))
    paths = simulate(model, {"EUR": discount}, {}, grid,
        SimulationConfig(7, 29, "EUR", "EUR", "LGM", run_id="negative-curve-stress"))
    history = {(r.trade_id, r.leg_no, r.cashflow_no): market.fixings[(r.index, r.fixing_date)]
               for r in source if r.index and r.fixing_date <= asof}
    assert history and all(value < 0 for value in history.values())

    def independent_cashflow_pv(r):
        if r.index is None:
            rate = r.fixed_rate
        elif r.fixing_date <= asof:
            rate = history[(r.trade_id, r.leg_no, r.cashflow_no)]
        else:
            rate = (projection.discount_date(r.index_value_date)
                    / projection.discount_date(r.index_maturity_date) - 1.) / r.index_accrual
        return (-1 if r.payer else 1) * r.notional * r.accrual * (rate + r.spread) * discount.discount_date(r.pay_date)

    expected = fsum(independent_cashflow_pv(r) for r in source)
    deterministic = evaluate_cashflows(request, source, market, projection_mode=NAMED_INDEX_FORWARD)
    ordinary = price(request.context, request.portfolio, deterministic, market).valuations[0].npv_local
    assert ordinary == pytest.approx(expected, abs=2e-7, rel=0)
    path_marks = price_named_index_swap_paths(source, paths, discount, projection, params,
                                                       observed_fixings=history)
    np.testing.assert_allclose(path_marks.values[0], expected, atol=2e-7, rtol=0)
    np.testing.assert_equal(np.ptp(path_marks.values, axis=1), 0.)
    for row in stubs:
        result = price_named_index_swap_paths((row,), paths, discount, projection, params,
                                                        observed_fixings={})
        assert independent_cashflow_pv(row) < 0
        np.testing.assert_allclose(result.values[0], independent_cashflow_pv(row), atol=2e-8, rtol=0)
        np.testing.assert_array_equal(result.values[-1], 0.)


@pytest.mark.parametrize("volatility", [0., 1e-14, 1e-8, .001, .01])
@pytest.mark.parametrize("rate", [-.03, -.015, 1e-12])
def test_negative_rate_normal_european_swaption_parity(rate, volatility):
    asof = date(2025, 1, 2)
    expiry, start, end = date(2026, 1, 2), date(2026, 1, 9), date(2031, 1, 9)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(ql.Date.from_date(asof), rate, ql.Actual365Fixed()))
    underlying = UnderlyingSwap(start, end, 1_000_000., -.015, True, "EUR", "EUR-EURIBOR-6M",
        "1Y", "6M", ql.TARGET(), ql.TARGET(), ql.TARGET(), ql.ModifiedFollowing,
        ql.ModifiedFollowing, ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis),
        ql.Actual360(), 2)
    results = []
    for payer in (True, False):
        spec = EuropeanSwaptionSpec(replace(underlying, payer=payer), expiry, "Physical", "PhysicalOTC",
            start, "normal", volatility)
        result = price_european_swaption(spec, asof=asof, discount_curve=curve, forwarding_curve=curve)
        oracle = ql.bachelierBlackFormula(ql.Option.Call if payer else ql.Option.Put,
            underlying.fixed_rate, result.fair_rate, volatility, result.fixed_annuity)
        assert result.option_pv >= 0.
        assert result.option_pv == pytest.approx(oracle, abs=1e-8, rel=0)
        results.append(result)
    payer, receiver = results
    assert payer.option_pv - receiver.option_pv == pytest.approx(
        payer.fixed_annuity * (payer.fair_rate - underlying.fixed_rate), abs=1e-8, rel=0)


@pytest.mark.parametrize("stddev", [0., 1e-14, 1e-9, .01])
def test_negative_normal_optionlet_atm_and_intrinsic_limit(stddev):
    strike = -.02
    forwards = np.array([-.03, strike - 1e-12, strike, strike + 1e-12, -.01])
    call = bachelier_optionlet_unit_value(forwards, strike, stddev, True)
    put = bachelier_optionlet_unit_value(forwards, strike, stddev, False)
    # Normal negative strikes are valid; at the money near-zero volatility
    # is small but nonzero. Tail relative precision is audited separately.
    for actual, kind in ((call, ql.Option.Call), (put, ql.Option.Put)):
        np.testing.assert_allclose(actual,
            [ql.bachelierBlackFormula(kind, strike, f, stddev) for f in forwards], atol=1e-14, rtol=0)
    np.testing.assert_allclose(call-put, forwards-strike, atol=1e-14, rtol=0)
    assert call[2] == pytest.approx(stddev / np.sqrt(2*np.pi), rel=1e-14, abs=0.)


def _cross_model(alpha, sigma, rho):
    ccys = ("CHF", "JPY")
    # Negative flat curves, zero mean reversion: closed-form transition
    # covariance available independently of the implementation quadrature.
    rates = (-.012, -.003)
    curves = tuple((ccy, ContinuousCurveView(ASOF, "ACT/365F", "FlatForward", 30., ccy,
        lambda d: (d-ASOF).days/365., lambda t, r=r: exp(-r*t),
        ((0., 1.), (30., exp(-r*30.))))) for ccy, r in zip(ccys, rates))
    params = tuple((ccy, LGMParams.constant(a, 0., model_reference_date=ASOF,
        model_day_counter="ACT/365F", provenance="rank-stress")) for ccy, a in zip(ccys, alpha))
    corr = np.full((3,3), rho); np.fill_diagonal(corr, 1.)
    return CrossAssetLgmSpec(ccys[0], ccys, params, curves,
        (FxLgmFactor(ccys[1], ccys[0], (), (sigma,)),), tuple(map(tuple, corr)), "LGM", "ACT/365F")


@pytest.mark.parametrize("alpha,sigma", [((0.,0.),0.), ((1e-14,2e-14),1e-14),
    ((.01,.01),0.), ((.01,.0100000000001),1e-14), ((.01,.02),.1), ((0.,.01),.1)])
@pytest.mark.parametrize("rho", [1., 1.-1e-14, 1.-1e-10, .9999, -.5])
@pytest.mark.parametrize("t", [1./365., 1., 20.])
def test_rank_sensitive_cross_asset_covariance(alpha, sigma, rho, t):
    spec = _cross_model(alpha, sigma, rho)
    actual = np.asarray(cross_asset_transition(spec, 0., t).covariance)
    # D(u) = [[a,0,0],[0,b,0],[a*(t-u),-b*(t-u),sigma]].
    # Integrate D R D' directly using independent two-point Gaussian
    # quadrature (degree 2 polynomial, mathematically exact).
    a, b = alpha
    points = (t/2*(1.-1./np.sqrt(3.)), t/2*(1.+1./np.sqrt(3.)))
    corr = np.asarray(spec.correlation)
    expected = np.zeros((3,3))
    for u in points:
        diffusion = np.array([[a,0.,0.],[0.,b,0.],[a*(t-u),-b*(t-u),sigma]])
        expected += t/2 * (diffusion @ corr @ diffusion.T)
    scale = max(float(np.max(np.abs(expected))), 1e-300)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12*scale)
    factor = _ore_exact_covariance_factor(actual)
    np.testing.assert_allclose(factor @ factor.T, actual, rtol=1e-12, atol=1e-12*scale)
    assert np.linalg.eigvalsh(actual)[0] >= -1e-12 * scale


def test_zero_rate_and_fx_vol_carry_and_invalid_correlation():
    spec = _cross_model((0.,0.),0.,1.)
    dates = (ASOF, ASOF+timedelta(days=1), ASOF+timedelta(days=365), ASOF+timedelta(days=730))
    times = tuple((d-ASOF).days/365 for d in dates)
    grid = SimulationGrid(dates, times, "ACT/365F")
    stream = SobolBridgeStream(19, times, spec.factor_order, tuple(range(17)), "domestic_cross_asset")
    generated = simulate_cross_asset_paths(spec, grid, stream, 17,
        initial_rate_states={"CHF":0.,"JPY":0.}, initial_fx_spots={"JPYCHF":.006})
    np.testing.assert_array_equal(generated.rate("CHF"), 0.)
    np.testing.assert_array_equal(generated.rate("JPY"), 0.)
    expected = np.array([log(.006)+(-.012+.003)*t for t in times])
    np.testing.assert_allclose(generated.fx_log_spot("JPYCHF"), np.repeat(expected[:,None],17,axis=1),
        atol=2e-15, rtol=0)
    with pytest.raises(ValueError, match="invalid ordered LGM"):
        replace(spec, correlation=((1.,.99,.99),(.99,1.,-.99),(.99,-.99,1.)))


def test_near_offset_global_pfe_and_native_storage_are_distinct():
    ids = ("receive", "pay", "other" )
    paths = tuple(range(17)); dates = (ASOF, ASOF+timedelta(days=1), ASOF+timedelta(days=5))
    identity = ScenarioIdentity("offset", "CHF", "CHF", "LGM", ASOF, "ACT/365F", paths)
    # Native FloatNPVCube rounds each trade independently before netting;
    # tiny residuals around a float32 ULP may disappear by design.
    raw = np.zeros((3,len(paths),len(dates)))
    raw[0,:,:] = 1e8
    raw[1,:,:] = -1e8
    raw[1,:,1] += np.arange(-8.,9.)
    raw[1,:,2] += np.arange(8.,-9.,-1)
    raw[2,:,:] = -10.
    cube = TradeMarkCube(ids, dates, raw, "CHF", "ACT/365F", paths, identity)
    assignments = NettingAssignments(ids, ("legal-net","legal-net","other-net"))
    numeraires = NumerairePaths(dates, np.ones((len(paths),len(dates))),"ACT/365F",paths,identity)
    stored = store_native_swap_cube(deflate_marks(cube,numeraires))
    for values, reducer, model in ((raw, aggregate_raw_exposures, cube),
            (raw.astype(np.float32).astype(float), aggregate_exposures, stored)):
        for q in (0., .5, .95, 1.):
            observed = reducer(model, assignments, quantile=q)
            for net, indices in (("legal-net", (0,1)), ("other-net", (2,))):
                totals = [tuple(fsum(float(values[i,p,d]) for i in indices) for p in paths)
                          for d in range(len(dates))]
                assert observed[net].epe == tuple(fsum(max(v,0.) for v in x)/len(paths) for x in totals)
                assert observed[net].ene == tuple(fsum(max(-v,0.) for v in x)/len(paths) for x in totals)
                assert observed[net].pfe == tuple(max(sorted(x)[floor(q*(len(paths)-1)+.5)],0.) for x in totals)
    assert raw[0,9,1]+raw[1,9,1] == 1.
    assert stored.values[0,9,1]+stored.values[1,9,1] == 0.
