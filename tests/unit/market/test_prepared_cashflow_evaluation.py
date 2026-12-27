from dataclasses import replace
from datetime import date

import QuantLib as ql
import pytest

from ingot.conventions.indices import IndexOverrideSpec, make_index
from ingot.domain import RunRequest, Swap, SwapLeg, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.market import evaluation
from ingot.market.evaluation import prepare_cashflow_evaluator
from ingot.market_types import BuiltMarket


_INDEX = "GBP-LIBOR-3M"


@pytest.fixture
def inputs(tmp_path):
    asof = date(2025, 2, 7)
    end = date(2025, 11, 7)
    leg = SwapLeg(False, "GBP", 1_000_000, "float", asof, end, "3M",
                  "UK", "Following", "Following", "ACT/365F",
                  index=_INDEX, fixing_days_explicit=False)
    request = RunRequest(
        ValuationContext(asof, "GBP"), (Swap("test", "BANK", "NET", (leg,)),),
        tmp_path, tmp_path, tmp_path, None, tmp_path, tmp_path, tmp_path, "default", {},
    )
    curve = ql.FlatForward(ql.Date.from_date(asof), 0.031, ql.Actual365Fixed())
    market = BuiltMarket(asof, "GBP", {"GBP": curve}, {_INDEX: curve}, {}, {},
                         {"discount:GBP": {"curve_id": "discount"}})
    return request, market


@pytest.fixture
def projection_calls(monkeypatch):
    calls = []
    original = evaluation.ql_ibor_coupon_projection_period

    def count(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "ql_ibor_coupon_projection_period", count)
    return calls


def test_reuses_only_geometry_across_live_markets(inputs, projection_calls):
    request, market = inputs
    rows = compile_cashflow_specs(request)
    assert rows[0].fixing_date == market.asof
    bump = ql.FlatForward(ql.Date.from_date(market.asof), 0.037, ql.Actual365Fixed())
    changed = replace(market, forwarding_curves={_INDEX: bump})
    observed = replace(changed, fixings={(_INDEX, market.asof): 0.04})
    before = ql.Settings.instance().evaluationDate
    baseline = [evaluate_cashflows(request, rows, item) for item in (market, changed, observed)]
    assert baseline[0][0].fixing_value != baseline[1][0].fixing_value
    assert baseline[2][0].fixing_value == 0.04
    projection_calls.clear()
    evaluate = prepare_cashflow_evaluator(request, rows)
    states = (market, changed, observed, market)
    assert [evaluate(item) for item in states] == [*baseline, baseline[0]]
    assert len(projection_calls) == len(rows)
    assert ql.Settings.instance().evaluationDate == before


def test_calendar_override_and_global_mutation_do_not_reuse_geometry(inputs, projection_calls):
    request, market = inputs
    rows = compile_cashflow_specs(request)
    evaluate = prepare_cashflow_evaluator(request, rows)
    original = evaluate(market)
    projection_calls.clear()

    calendar = make_index(_INDEX).fixingCalendar()
    day = ql.Date.from_date(rows[-1].accrual_end)
    assert calendar.isBusinessDay(day)
    try:
        calendar.addHoliday(day)
        changed = evaluate(market)
        assert len(projection_calls) == len(rows)
        assert changed == evaluate_cashflows(request, rows, market)
        assert changed[-1].fixing_value != original[-1].fixing_value
    finally:
        calendar.removeHoliday(day)

    fixing = ql.Date.from_date(rows[0].fixing_date)
    try:
        calendar.addHoliday(fixing)
        with pytest.raises(UnsupportedInputError, match="valid index fixing date"):
            evaluate(market)
    finally:
        calendar.removeHoliday(fixing)

    projection_calls.clear()
    override = IndexOverrideSpec(_INDEX, "JoinHolidays(UK, US)", "A360", 1, "MF", False)
    custom = replace(market, index_overrides={_INDEX: override})
    assert evaluate(custom) == evaluate_cashflows(request, rows, custom)
    assert len(projection_calls) == 2 * len(rows)
    projection_calls.clear()
    assert evaluate(market) == original
    assert not projection_calls


def test_lag_modes_and_dates_bind_to_separate_evaluators(inputs, projection_calls):
    request, market = inputs
    rows = compile_cashflow_specs(request)
    warm = prepare_cashflow_evaluator(request, rows)
    before = ql.Settings.instance().evaluationDate
    initial = warm(market)
    named_request = replace(request, use_at_par_coupons_trades=False, imply_todays_fixings=True)
    named = prepare_cashflow_evaluator(named_request, rows)
    assert named(market) == evaluate_cashflows(named_request, rows, market)

    trade, = request.portfolio
    leg, = trade.legs
    lagged_leg = replace(leg, fixing_days=1, fixing_days_explicit=True)
    lagged_request = replace(request, portfolio=(replace(trade, legs=(lagged_leg,)),))
    lagged = prepare_cashflow_evaluator(lagged_request, rows)
    # Retain the same schedule here to isolate the lag's effect on the
    # projected end, rather than its separate effect on schedule generation.
    assert lagged(market) == evaluate_cashflows(lagged_request, rows, market)
    assert lagged(market)[0].fixing_value != initial[0].fixing_value

    later = date(2025, 2, 10)
    further_request = replace(request, context=replace(request.context, asof=later))
    further_market = replace(market, asof=later)
    further = prepare_cashflow_evaluator(further_request, rows)
    with pytest.raises(ValueError, match="built market asof"):
        warm(further_market)
    with pytest.raises(UnsupportedInputError, match="missing historical fixing"):
        further(further_market)
    historical = replace(further_market, fixings={(_INDEX, market.asof): 0.04})
    assert further(historical) == evaluate_cashflows(further_request, rows, historical)
    assert further(historical)[0].fixing_value == 0.04
    assert warm(market) == initial
    assert ql.Settings.instance().evaluationDate == before


def test_prepared_fixed_payment_dates_still_use_live_discount_factors(inputs, monkeypatch):
    request, market = inputs
    trade, = request.portfolio
    leg, = trade.legs
    fixed = replace(leg, leg_type="fixed", index=None, fixed_rate=0.035)
    request = replace(request, portfolio=(replace(trade, legs=(fixed,)),))
    rows = compile_cashflow_specs(request)
    quote = ql.SimpleQuote(0.031)
    curve = ql.FlatForward(ql.Date.from_date(market.asof), ql.QuoteHandle(quote), ql.Actual365Fixed())
    state = replace(market, discount_curves={"GBP": curve})
    date_calls = []
    original = evaluation._date

    def counted(value):
        date_calls.append(value)
        return original(value)

    monkeypatch.setattr(evaluation, "_date", counted)
    evaluate = prepare_cashflow_evaluator(request, rows)
    assert sorted(date_calls) == sorted({row.pay_date for row in rows})
    date_calls.clear()
    first = evaluate(state)
    quote.setValue(0.047)
    second = evaluate(state)
    assert date_calls == [market.asof, market.asof]
    assert [row.discount_factor for row in first] != [row.discount_factor for row in second]
    assert second == evaluate_cashflows(request, rows, state)
    assert {row.coupon for row in second} == {0.035}
