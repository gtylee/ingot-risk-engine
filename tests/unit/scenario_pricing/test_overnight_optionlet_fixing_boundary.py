"""ORE optionlet fixing forecasts are not history until the next update."""
from datetime import date
from types import SimpleNamespace

import pytest

from ingot.cashflows.native_path_book import OvernightPathCoupon
from ingot.scenario_pricing.lgm_overnight_path_marks import iter_overnight_rate_path_states


def test_started_optionlet_uses_todays_forecast_then_releases_last_fixing():
    previous, today, tomorrow, payment = (
        date(2017, 8, day) for day in (7, 8, 9, 10)
    )
    weight = 1 / 360
    coupon = OvernightPathCoupon(
        "SONIA-floor", 1, 1, payment, previous, tomorrow, 2 * weight,
        2 * weight, "coupon", 1_000_000., True, "GBP", "GBP-SONIA", 0.,
        (previous, today), (previous, today, tomorrow), (weight, weight),
    )
    historical_rate, today_forecast, released_rate = 0.01, 0.02, 0.05
    calls = []

    def index_rate(valuation, fixing, start, end, accrual):
        calls.append((valuation, fixing))
        return historical_rate if fixing == previous else released_rate

    def conditional_bond(currency, valuation, maturity, *, curve):
        assert (currency, valuation, curve) == ("GBP", today, "projection")
        return 1. if maturity == today else 1. / (1. + today_forecast * weight)

    market = SimpleNamespace(
        projection_curves={"GBP-SONIA": SimpleNamespace(curve="projection")},
        conditional_projection_curves={},
        conditional_bond=conditional_bond,
    )
    fixing = SimpleNamespace(rate=index_rate)
    rows = list(iter_overnight_rate_path_states(
        (coupon,), (today, tomorrow, payment), market, {"GBP-SONIA": fixing}
    ))
    history = 1. + historical_rate * weight
    expected_today = (history * (1. + today_forecast * weight) - 1.) / (2 * weight)
    expected_tomorrow = (history * (1. + released_rate * weight) - 1.) / (2 * weight)
    assert calls == [(today, previous), (tomorrow, today)]
    assert [row[1] for row in rows] == [0, 1]
    assert rows[0][2:] == pytest.approx((history, 1. + today_forecast * weight, expected_today))
    assert rows[1][2:] == pytest.approx(
        (history * (1. + released_rate * weight), 1., expected_tomorrow)
    )
