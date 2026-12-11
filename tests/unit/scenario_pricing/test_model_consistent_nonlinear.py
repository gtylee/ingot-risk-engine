"""Conditional nonlinear values must use the model that generated paths."""
from datetime import date, timedelta
from math import exp, sqrt

import numpy as np
import pytest
import QuantLib as ql

from ingot.curve_views import ContinuousCurveView
from ingot.products.capfloor import CapFloorContract
from ingot.products.fx_option import FxOptionContract
from ingot.scenario_pricing.domestic_capfloor import (
    price_domestic_capfloor_model_paths, price_domestic_capfloor_paths,
)
from ingot.scenario_pricing.domestic_fx_option import (
    price_domestic_fx_option, price_domestic_fx_option_model_paths,
)
from ingot.scenario_pricing.types import (
    MARKET_SURFACE_DIAGNOSTIC, MODEL_CONSISTENT_CONDITIONAL,
)
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec


def _curve(asof: date, currency: str, rate: float):
    return ContinuousCurveView(
        asof, "ACT/365F", "FlatForward", 12.0, currency,
        lambda day: (day-asof).days/365.0,
        lambda time: exp(-rate*time),
    )


def _domestic_paths(models, curves, spot, dates, count, run_id,
                    domestic="EUR", foreign="GBP"):
    asof = dates[0]
    grid = SimulationGrid(tuple(dates),
        tuple((day-asof).days/365.0 for day in dates), "ACT/365F")
    stream = RandomStreamSpec(1729, len(dates)-1, DOMESTIC_FACTOR_ORDER,
                              tuple(range(count)))
    return simulate_domestic(models, curves, spot, grid, stream,
                             domestic, foreign, run_id=run_id)


def _capfloor_case(asof):
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    start, end = date(2026, 6, 8), date(2026, 9, 8)
    schedule_convention = ql.ModifiedFollowing
    schedule = ql.Schedule(
        ql.Date.from_date(start), ql.Date.from_date(end), ql.Period("3M"),
        calendar, schedule_convention, schedule_convention,
        ql.DateGeneration.Forward, False,
    )
    index = ql.USDLibor(ql.Period("3M"))
    leg = ql.IborLeg(
        [1.0], schedule, index, ql.Actual360(), ql.ModifiedFollowing,
        [2], [1.0], [0.0], withIndexedCoupons=False,
    )
    coupon = ql.as_floating_rate_coupon(leg[0])
    fixing = coupon.fixingDate().to_date()
    payment = coupon.date().to_date()
    value = index.valueDate(coupon.fixingDate()).to_date()
    forecast_end = index.valueDate(index.fixingDate(coupon.accrualEndDate())).to_date()
    contract = CapFloorContract(
        "model-cap", "cap", 1, start, end, 1_000_000.0, .025, None,
        "USD", "USD-LIBOR-3M", "3M", calendar,
        index.fixingCalendar(), schedule_convention, schedule_convention,
        ql.ModifiedFollowing, ql.DateGeneration.Forward, False,
        ql.Actual360(), 2, 1.0, 0.0,
    )
    dates = tuple(sorted({asof, asof+timedelta(days=60), fixing, payment}))
    return contract, fixing, payment, value, forecast_end, coupon.accrualPeriod(), dates


def _capfloor_paths(alpha, count=1):
    asof = date(2026, 1, 5)
    contract, fixing, payment, value, forecast_end, coupon_accrual, dates = _capfloor_case(asof)
    curves = {"USD": _curve(asof, "USD", .02), "EUR": _curve(asof, "EUR", .015)}
    rates = {
        "USD": LGMParams.constant(alpha, .03, model_reference_date=asof,
            model_day_counter="ACT/365F", provenance="manual-cap-model"),
        "EUR": LGMParams.constant(0.0, .02, model_reference_date=asof,
            model_day_counter="ACT/365F", provenance="manual-numeraire-model"),
    }
    models = MultiCcyLgmParams(
        rates, {"EUR/USD": ((), (0.0,))},
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    paths = _domestic_paths(models, curves, 1.0, dates, count,
                            f"domestic-capfloor-{alpha}-{count}",
                            domestic="USD", foreign="EUR")
    return contract, fixing, payment, value, forecast_end, coupon_accrual, models, curves, paths


def test_model_capfloor_deterministic_limit_and_surface_separation():
    contract, fixing, payment, value, forecast_end, coupon_accrual, models, curves, paths = _capfloor_paths(0.0)
    projection = curves["USD"]
    index = ql.USDLibor(ql.Period("3M"))
    index_accrual = index.dayCounter().yearFraction(
        ql.Date.from_date(value), ql.Date.from_date(forecast_end))
    forward = (projection.discount_date(value)/projection.discount_date(forecast_end)-1.0)/index_accrual
    expected = (contract.notional*coupon_accrual*max(forward-contract.cap_strike, 0.0)
                * curves["USD"].discount_date(payment))
    model_value = price_domestic_capfloor_model_paths(
        contract, paths, models, curves, curves["USD"], curves["USD"], {})
    assert model_value.pricing_semantics == MODEL_CONSISTENT_CONDITIONAL
    assert model_value.is_model_consistent_conditional
    assert model_value.marks[0] == pytest.approx(expected, abs=1e-8)
    assert model_value.marks[0] == pytest.approx(model_value.marks[0, 0], abs=1e-12)

    diagnostic = price_domestic_capfloor_paths(
        contract, paths, models, curves, curves["USD"], curves["USD"],
        lambda _obs, _fixing, _strike: .02, {})
    assert diagnostic.pricing_semantics == MARKET_SURFACE_DIAGNOSTIC
    assert not diagnostic.is_model_consistent_conditional
    assert diagnostic.marks[0, 0] > model_value.marks[0, 0]
    with pytest.raises(TypeError):
        price_domestic_capfloor_model_paths(
            contract, paths, models, curves, curves["USD"], curves["USD"], {},
            volatility_for_remaining=lambda *_: .02)


def test_model_capfloor_nonzero_lgm_paths_match_discounted_payoff_mean():
    contract, _fixing, payment, _value, _forecast_end, _accrual, models, curves, paths = (
        _capfloor_paths(.015, count=30000))
    result = price_domestic_capfloor_model_paths(
        contract, paths, models, curves, curves["USD"], curves["USD"], {})
    assert result.pricing_semantics == MODEL_CONSISTENT_CONDITIONAL
    observation_row = paths.grid.calendar_dates.index(paths.grid.calendar_dates[1])
    assert np.std(result.marks[observation_row], ddof=1) > 0
    pay_row = paths.grid.calendar_dates.index(payment)
    discounted = result.paid_cashflows[pay_row] * paths.domestic_deflator[pay_row]
    standard_error = np.std(discounted, ddof=1)/sqrt(discounted.size)
    assert abs(float(np.mean(discounted))-float(result.marks[0, 0])) <= 5*standard_error + 1e-9


def test_model_capfloor_rejects_discount_curve_outside_path_identity():
    contract, _fixing, _payment, _value, _forecast_end, _accrual, models, curves, paths = (
        _capfloor_paths(.01))
    wrong_discount = _curve(paths.grid.calendar_dates[0], "USD", .04)
    with pytest.raises(ValueError, match="discount curve differs"):
        price_domestic_capfloor_model_paths(
            contract, paths, models, curves, wrong_discount, curves["USD"], {})


def _fx_paths(alpha_domestic, alpha_foreign, fx_vol, count=1):
    asof = date(2026, 1, 5)
    expiry = asof+timedelta(days=365)
    middle = asof+timedelta(days=182)
    rates = {
        "EUR": LGMParams.constant(alpha_domestic, .03,
            model_reference_date=asof, model_day_counter="ACT/365F",
            provenance="manual-FX-domestic"),
        "GBP": LGMParams.constant(alpha_foreign, .05,
            model_reference_date=asof, model_day_counter="ACT/365F",
            provenance="manual-FX-foreign"),
    }
    models = MultiCcyLgmParams(
        rates, {"GBP/EUR": ((), (fx_vol,))},
        ((1.0, .2, -.15), (.2, 1.0, .25), (-.15, .25, 1.0)),
    )
    curves = {"EUR": _curve(asof, "EUR", .025), "GBP": _curve(asof, "GBP", .015)}
    dates = (asof, middle, expiry)
    paths = _domestic_paths(models, curves, 1.15, dates, count,
                            f"domestic-fx-option-{alpha_domestic}-{fx_vol}-{count}")
    call = FxOptionContract("gbp-call", expiry, "Call", "GBP", 1_000_000,
                            "EUR", 1_180_000)
    put = FxOptionContract("gbp-put", expiry, "Put", "GBP", 1_000_000,
                           "EUR", 1_180_000)
    return call, put, models, curves, paths


def test_model_fx_option_matches_ore_black_variance_and_put_call_parity():
    call, put, models, curves, paths = _fx_paths(0.0, 0.0, .12)
    call_value = price_domestic_fx_option_model_paths(call, paths, models, curves)
    put_value = price_domestic_fx_option_model_paths(put, paths, models, curves)
    assert call_value.pricing_semantics == MODEL_CONSISTENT_CONDITIONAL
    assert call_value.is_model_consistent_conditional
    assert call_value.marks[0, 0] > 0
    expiry_time = paths.grid.model_times[-1]
    variance = .12**2*expiry_time
    forward = 1.15*curves["GBP"].discount(expiry_time)/curves["EUR"].discount(expiry_time)
    expected = ql.blackFormula(ql.Option.Call, call.strike, forward, sqrt(variance),
                               curves["EUR"].discount(expiry_time))*call.bought_amount
    assert call_value.marks[0, 0] == pytest.approx(expected, abs=1e-7)
    parity = call_value.marks[0, 0]-put_value.marks[0, 0]
    expected_parity = call.bought_amount*(1.15*curves["GBP"].discount(expiry_time)
                                            - call.strike*curves["EUR"].discount(expiry_time))
    assert parity == pytest.approx(expected_parity, abs=1e-7)
    expiry_row = paths.grid.calendar_dates.index(call.expiry)
    assert np.count_nonzero(call_value.marks[expiry_row]) == 0
    assert np.all(call_value.paid_cashflows[expiry_row] >= 0)


def test_model_fx_option_crossasset_variance_is_a_discounted_martingale():
    call, _put, models, curves, paths = _fx_paths(.01, .014, .12, count=30000)
    result = price_domestic_fx_option_model_paths(call, paths, models, curves)
    expiry_row = paths.grid.calendar_dates.index(call.expiry)
    discounted = result.paid_cashflows[expiry_row] * paths.domestic_deflator[expiry_row]
    standard_error = np.std(discounted, ddof=1)/sqrt(discounted.size)
    assert abs(float(np.mean(discounted))-float(result.marks[0, 0])) <= 5*standard_error + 1e-8
    middle_row = 1
    assert np.std(result.marks[middle_row], ddof=1) > 0


def test_model_fx_rejects_independent_volatility_and_preserves_diagnostic_route():
    call, _put, zero_model, curves, zero_paths = _fx_paths(0.0, 0.0, 0.0)
    nonzero_model = MultiCcyLgmParams(
        zero_model.ir_params, {"GBP/EUR": ((), (.2,))}, zero_model.correlation)
    with pytest.raises(ValueError, match="differ from path identity"):
        price_domestic_fx_option_model_paths(call, zero_paths, nonzero_model, curves)
    with pytest.raises(TypeError):
        price_domestic_fx_option_model_paths(
            call, zero_paths, zero_model, curves,
            volatility_for_remaining=lambda *_: .2)
    diagnostic = price_domestic_fx_option(
        call, zero_paths, zero_model, curves,
        lambda _obs, _expiry, _strike: .2)
    assert diagnostic.pricing_semantics == MARKET_SURFACE_DIAGNOSTIC
    assert not diagnostic.is_model_consistent_conditional
    assert diagnostic.marks[0, 0] > 0


@pytest.mark.parametrize("volatility_type,shift", [
    ("Lognormal", 0.0), ("ShiftedLognormal", .03),
])
def test_black_capfloor_direct_surface_scenario_mark_and_paid_partition(volatility_type, shift):
    contract, fixing, payment, value, forecast_end, accrual, models, curves, paths = (
        _capfloor_paths(.01))
    index = ql.USDLibor(ql.Period("3M"))
    index_accrual = index.dayCounter().yearFraction(
        ql.Date.from_date(value), ql.Date.from_date(forecast_end))
    forward = (curves["USD"].discount_date(value)
               / curves["USD"].discount_date(forecast_end)-1.0)/index_accrual
    requested = []
    vol = .24
    result = price_domestic_capfloor_paths(
        contract, paths, models, curves, curves["USD"], curves["USD"],
        lambda observation, expiry, strike: requested.append((observation, expiry, strike)) or vol,
        {}, volatility_type=volatility_type, displacement=shift)
    stddev = vol*sqrt((fixing-paths.grid.calendar_dates[0]).days/365.)
    expected = (contract.notional*accrual*curves["USD"].discount_date(payment)
        * ql.blackFormula(ql.Option.Call, contract.cap_strike, forward, stddev, 1., shift))
    assert result.marks[0, 0] == pytest.approx(expected, abs=1e-8)
    assert requested and all(row[2] == pytest.approx(contract.cap_strike) for row in requested)
    assert result.paid_cashflows[paths.grid.calendar_dates.index(payment), 0] > 0
    assert np.count_nonzero(result.marks[paths.grid.calendar_dates.index(payment)]) == 0
    with pytest.raises(ValueError, match="volatility type or displacement"):
        price_domestic_capfloor_paths(
            contract, paths, models, curves, curves["USD"], curves["USD"],
            lambda *_: vol, {}, volatility_type="Lognormal", displacement=.03)
