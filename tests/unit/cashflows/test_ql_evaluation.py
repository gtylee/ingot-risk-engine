from datetime import date
from math import exp

import pytest
import QuantLib as ql

from ingot.cashflows.ql_evaluation import (DatedDiscountCurveInput,
                                            HistoricalIborCashflow, evaluate_historical_ibor)


@pytest.mark.parametrize("name,basis,fixing_date", [
    ("EUR-EURIBOR-3M", "Actual/360", date(2026, 3, 18)),
    ("GBP-LIBOR-3M", "Actual/365 (Fixed)", date(2026, 3, 20)),
    ("USD-LIBOR-3M", "Actual/360", date(2026, 3, 18)),
])
def test_named_index_historical_amount_and_independent_discount(name, basis, fixing_date):
    cashflow = HistoricalIborCashflow(name, date(2026, 3, 20), date(2026, 6, 22),
                                      date(2026, 6, 22), 1_000_000, basis, spread=.001)
    asof = date(2026, 4, 1)
    value = evaluate_historical_ibor(cashflow, asof=asof,
                                     historical_fixings={fixing_date: .03},
                                     forward_flat_rate=.025, discount_flat_rate=.02,
                                     today_fixing="projected")
    days = (cashflow.accrual_end - cashflow.accrual_start).days
    fraction = days / (360 if basis == "Actual/360" else 365)
    independent = 1_000_000 * fraction * .031
    discount = exp(-.02 * (cashflow.payment_date - asof).days / 365)
    assert value.fixing_date == fixing_date
    assert value.fixing == .03
    assert value.accrual_fraction == pytest.approx(fraction, abs=1e-15)
    assert value.amount == pytest.approx(independent, abs=1e-10)
    assert value.npv == pytest.approx(independent * discount, abs=1e-10)
    assert value.swap_engine_npv == pytest.approx(value.npv, abs=1e-10)


def test_missing_required_history_and_today_policy():
    cashflow = HistoricalIborCashflow("GBP-LIBOR-3M", date(2026, 3, 20),
                                      date(2026, 6, 22), date(2026, 6, 22),
                                      100, "Actual/365 (Fixed)")
    args = dict(asof=date(2026, 3, 20), historical_fixings={},
                forward_flat_rate=.02, discount_flat_rate=.02)
    with pytest.raises(ValueError, match="missing required historical fixing"):
        evaluate_historical_ibor(cashflow, **args, today_fixing="historical")
    projected = evaluate_historical_ibor(cashflow, **args, today_fixing="projected")
    observed = evaluate_historical_ibor(cashflow, **{**args, "historical_fixings":
                                                       {date(2026, 3, 20): .03}},
                                        today_fixing="historical")
    assert observed.fixing == .03
    assert projected.fixing != observed.fixing


def test_payment_date_boundary_is_explicit():
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                      date(2026, 6, 22), date(2026, 6, 22),
                                      100, "Actual/360")
    args = dict(asof=date(2026, 6, 22), historical_fixings={date(2026, 3, 18): .03},
                forward_flat_rate=.02, discount_flat_rate=.02,
                today_fixing="historical")
    excluded = evaluate_historical_ibor(cashflow, **args)
    included = evaluate_historical_ibor(cashflow, **args, include_settled_payment=True)
    assert excluded.npv == excluded.swap_engine_npv == 0
    assert included.npv == pytest.approx(included.amount, abs=1e-12)
    # QuantLib treats the one-leg Swap as expired on its payment date even
    # when CashFlows.npv explicitly includes that date's settlement flow.
    assert included.swap_engine_npv == 0


def test_parent_quantlib_settings_and_contaminated_history_survive_success_and_failure():
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    index = ql.Euribor3M()
    fixing = ql.Date(18, 3, 2026)
    index.addFixing(fixing, .09, True)
    try:
        settings.evaluationDate = ql.Date(1, 4, 2026)
        cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                          date(2026, 6, 22), date(2026, 6, 22),
                                          100, "Actual/360")
        args = dict(asof=date(2026, 4, 1), forward_flat_rate=.02,
                    discount_flat_rate=.02, today_fixing="historical")
        value = evaluate_historical_ibor(cashflow, historical_fixings={date(2026, 3, 18): .03}, **args)
        assert value.fixing == .03
        with pytest.raises(ValueError, match="missing required historical fixing"):
            evaluate_historical_ibor(cashflow, historical_fixings={}, **args)
        assert settings.evaluationDate == ql.Date(1, 4, 2026)
        assert index.fixing(fixing) == .09
    finally:
        index.clearFixings()
        settings.evaluationDate = previous


def test_reference_period_and_ex_coupon_are_explicit_inputs():
    with pytest.raises(ValueError, match="together"):
        HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                               date(2026, 6, 22), date(2026, 6, 22), 100,
                               "Actual/360", reference_period_start=date(2026, 3, 20))
    cashflow = HistoricalIborCashflow(
        "EUR-EURIBOR-3M", date(2026, 3, 20), date(2026, 6, 22),
        date(2026, 6, 22), 100, "Actual/360",
        reference_period_start=date(2026, 3, 20),
        reference_period_end=date(2026, 6, 22),
        ex_coupon_date=date(2026, 6, 19))
    result = evaluate_historical_ibor(cashflow, asof=date(2026, 4, 1),
                                      historical_fixings={date(2026, 3, 18): .03},
                                      forward_flat_rate=.02, discount_flat_rate=.02,
                                      today_fixing="projected")
    assert result.amount > 0


@pytest.mark.parametrize("end", [date(2026, 4, 20), date(2026, 6, 22),
                                       date(2026, 9, 21)])
@pytest.mark.parametrize("gearing,spread", [(1.0, 0.0), (1.7, -.002)])
def test_projected_regular_short_long_coupon_uses_coupon_forecast(end, gearing, spread):
    start = date(2026, 3, 20)
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", start, end, end,
                                      1_000_000, "Actual/360",
                                      gearing=gearing, spread=spread)
    value = evaluate_historical_ibor(cashflow, asof=date(2026, 3, 17),
                                     historical_fixings={}, forward_flat_rate=.025,
                                     discount_flat_rate=.02, today_fixing="projected")
    accrual = (end - start).days / 360
    expected_coupon_forecast = (exp(.025 * (end - start).days / 365) - 1) / accrual
    assert value.fixing == pytest.approx(expected_coupon_forecast, abs=1e-12)
    assert value.coupon_rate == pytest.approx(gearing * value.fixing + spread, abs=1e-12)
    assert value.amount == pytest.approx(1_000_000 * accrual * value.coupon_rate,
                                         abs=1e-10)
    assert value.npv == pytest.approx(value.amount * exp(-.02 * (end - date(2026, 3, 17)).days / 365),
                                      abs=1e-10)
    if end == date(2026, 4, 20):
        assert abs(value.index_fixing - value.fixing) > 5e-5


def test_today_published_fixing_is_coupon_applied_even_for_short_stub():
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                      date(2026, 4, 20), date(2026, 4, 20),
                                      1_000_000, "Actual/360", gearing=1.5, spread=.001)
    value = evaluate_historical_ibor(cashflow, asof=date(2026, 3, 18),
                                     historical_fixings={date(2026, 3, 18): .03},
                                     forward_flat_rate=.025, discount_flat_rate=.02,
                                     today_fixing="historical")
    assert value.fixing == value.index_fixing == .03
    assert value.amount == pytest.approx(1_000_000 * 31 / 360 * (1.5 * .03 + .001), abs=1e-10)


def test_nonflat_dated_forward_knots_match_independent_ql_coupon():
    asof = date(2026, 3, 17)
    knots = ((asof, 1.0), (date(2026, 4, 17), .998),
             (date(2026, 10, 17), .984))
    forward = DatedDiscountCurveInput(asof, "EUR6M", "fixture:forward", "A365F", knots)
    discount = DatedDiscountCurveInput(asof, "EUR1D", "fixture:discount", "A365F",
                                       ((asof, 1.0), (date(2026, 10, 17), .99)))
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-6M", date(2026, 3, 20),
                                      date(2026, 9, 21), date(2026, 9, 21),
                                      1_000_000, "Actual/360", gearing=1.2, spread=.001)
    value = evaluate_historical_ibor(cashflow, asof=asof, historical_fixings={},
                                     forward_flat_rate=None, discount_flat_rate=None,
                                     forward_curve=forward, discount_curve=discount,
                                     today_fixing="projected")
    qd = lambda day: ql.Date(day.day, day.month, day.year)
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = qd(asof)
        direct_curve = ql.DiscountCurve([qd(day) for day, _ in knots],
                                        [df for _, df in knots], ql.Actual365Fixed(),
                                        ql.NullCalendar(), ql.LogLinear())
        index = ql.Euribor6M(ql.YieldTermStructureHandle(direct_curve))
        direct = ql.IborCoupon(qd(cashflow.payment_date), cashflow.nominal,
                               qd(cashflow.accrual_start), qd(cashflow.accrual_end),
                               index.fixingDays(), index, cashflow.gearing,
                               cashflow.spread, dayCounter=ql.Actual360())
        ql.setCouponPricer(ql.Leg([direct]), ql.BlackIborCouponPricer())
        assert value.fixing == pytest.approx(direct.indexFixing(), abs=1e-12)
        assert value.amount == pytest.approx(direct.amount(), abs=1e-10)
    finally:
        ql.Settings.instance().evaluationDate = old
