from datetime import date
from math import exp

import pytest
import QuantLib as ql

from ingot.cashflows.ql_evaluation import HistoricalIborCashflow, evaluate_historical_ibor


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
