from __future__ import annotations

from datetime import date

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_zero_to_par_private import (
    SpreadedParCurveRole,
    evaluate_private_spreaded_par_quotes,
)
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars
from ingot.market_builders.spreaded_stress_curve import (
    SpreadedStressCurve,
    SpreadedStressCurveError,
)
from ingot.market_types import BuiltMarket
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument


def _private_case(shifts: tuple[float, ...]):
    asof = ql.Date(5, 3, 2024)
    day_counter = ql.Actual365Fixed()
    calendar = ql.NullCalendar()
    ql.Settings.instance().evaluationDate = asof
    source = ql.FlatForward(asof, 0.03, day_counter)
    source.enableExtrapolation()
    base_market = BuiltMarket(
        date(2024, 3, 5), "EUR", {"EUR": source}, {"EUR-ESTER": source},
        {}, {},
        {
            "discount:EUR": {"object_reference": "Yield/EUR/EUR-ESTER", "source_sha256": {"curve": "a" * 64}},
            "forward:EUR-ESTER": {"object_reference": "Yield/EUR/EUR-ESTER", "source_sha256": {"curve": "a" * 64}},
        },
    )
    instruments = tuple(
        RateParInstrument(
            RiskFactorKey("INDEX_CURVE", "EUR-ESTER", {"tenor": tenor}),
            tenor, "OIS", "EUR-ESTER-OIS", "EUR", "EUR-ESTER", False,
        )
        for tenor in ("1Y", "2Y", "3Y")
    )
    _, pillars = par_quotes_and_pillars(instruments, base_market, at_par=True)
    base_dates = tuple(sorted(set(pillars.values())))
    grid_times = tuple(day_counter.yearFraction(asof, d) for d in base_dates)
    grid_dfs = tuple(source.discount(d) for d in base_dates)
    shift_tenors = (ql.Period("1Y"), ql.Period("2Y"), ql.Period("3Y"))
    shift_times = tuple(day_counter.yearFraction(asof, asof + tenor) for tenor in shift_tenors)
    query_dates = tuple(asof + days for days in range(0, 365 * 10 + 1))
    query_times = tuple(day_counter.yearFraction(asof, d) for d in query_dates)
    query_dfs = tuple(source.discount(d) for d in query_dates)
    state = SpreadedStressCurve(
        "Yield/EUR/EUR-ESTER", "a" * 64, grid_times, grid_dfs,
        shift_times, shifts, "Absolute", query_times, query_dfs,
        "LogLinear", "FlatZero",
    )
    roles = (
        SpreadedParCurveRole("discount", "EUR", state, query_dates),
        SpreadedParCurveRole("forward", "EUR-ESTER", state, query_dates),
    )
    return instruments, base_market, roles


def test_zero_to_par_private_evaluator_preserves_base_and_binds_aliases():
    instruments, base, roles = _private_case((0.0, 0.0, 0.0))
    result = evaluate_private_spreaded_par_quotes(instruments, base, roles, at_par=True)
    for spec in instruments:
        assert result.quote_shifts[spec.key] == pytest.approx(0.0, abs=1e-12)
        assert result.base_quotes[spec.key] == pytest.approx(
            result.shifted_quotes[spec.key], abs=1e-12)
    assert result.pillars[instruments[1].key] > ql.Date(5, 3, 2026)


def test_zero_to_par_private_evaluator_applies_nonzero_knot_and_rejects_alias_conflict():
    instruments, base, roles = _private_case((0.0, 0.01, 0.0))
    result = evaluate_private_spreaded_par_quotes(instruments, base, roles, at_par=True)
    two_year = next(spec for spec in instruments if spec.tenor == "2Y")
    assert result.quote_shifts[two_year.key] > 0.005
    assert result.base_quotes[two_year.key] != result.shifted_quotes[two_year.key]

    _instrument, _base, valid_roles = _private_case((0.0, 0.01, 0.0))
    conflicting_state = _private_case((0.0, 0.02, 0.0))[2][0].state
    conflict = (valid_roles[0], SpreadedParCurveRole(
        "forward", "EUR-ESTER", conflicting_state, valid_roles[1].query_dates))
    with pytest.raises(SpreadedStressCurveError, match="aliased role"):
        evaluate_private_spreaded_par_quotes(instruments, base, conflict, at_par=True)


def test_zero_to_par_private_evaluator_rejects_wrong_selected_curve_identity():
    instruments, base, roles = _private_case((0.0, 0.01, 0.0))
    wrong_state = SpreadedStressCurve(
        "Yield/EUR/OTHER", roles[0].state.source_sha256,
        roles[0].state.grid_times, roles[0].state.base_discounts,
        roles[0].state.shift_times, roles[0].state.shifts,
        roles[0].state.shift_type, roles[0].state.query_times,
        roles[0].state.query_base_discounts,
        roles[0].state.interpolation, roles[0].state.extrapolation,
    )
    wrong = (SpreadedParCurveRole("discount", "EUR", wrong_state, roles[0].query_dates), roles[1])
    with pytest.raises(ValueError, match="selected source curve"):
        evaluate_private_spreaded_par_quotes(instruments, base, wrong, at_par=True)


def test_zero_to_par_private_evaluator_rejects_unsupported_shift_units():
    instruments, base, roles = _private_case((0.0, 0.01, 0.0))
    state = roles[0].state
    with pytest.raises(SpreadedStressCurveError, match="shift type"):
        SpreadedStressCurve(
            state.curve_id, state.source_sha256, state.grid_times, state.base_discounts,
            state.shift_times, state.shifts, "bp", state.query_times,
            state.query_base_discounts, state.interpolation, state.extrapolation,
        )
