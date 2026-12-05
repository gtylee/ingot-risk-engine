from datetime import date
from math import log
import pytest
import QuantLib as ql

from ingot.cashflows.overnight import (
    OvernightCoupon, OvernightPeriod, log_discount_growth,
    simple_rate_from_log_growth, value_overnight_coupon,
)


FRI = date(2026, 6, 5)
MON = date(2026, 6, 8)
TUE = date(2026, 6, 9)
WED = date(2026, 6, 10)


def coupon(method="compounded", **kwargs):
    return OvernightCoupon(
        index="USD-SOFR", periods=(OvernightPeriod(FRI, MON, FRI),
                                    OvernightPeriod(MON, TUE, MON)),
        payment_date=WED, notional=1_000_000, day_count_basis=360,
        method=method, **kwargs,
    )


@pytest.mark.parametrize("method", ["compounded", "averaged"])
def test_weekend_weight_and_hand_amount(method):
    c = coupon(method)
    result = value_overnight_coupon(c, MON, {FRI: .036}, {MON: .072},
                                    today_fixing="projected")
    first, second = .036 * 3 / 360, .072 / 360
    raw = first + second + first * second if method == "compounded" else first + second
    assert result.amount == pytest.approx(1_000_000 * raw, abs=1e-10)
    assert result.accrued_amount == pytest.approx(1_000_000 * first, abs=1e-10)
    assert result.observed_fixings == (FRI,)
    assert result.projected_fixings == (MON,)
    assert result.payment_date == WED


def test_quantlib_day_count_primitive_and_holiday_span():
    # A caller-resolved Thursday-to-Tuesday period can span a local holiday
    # and weekend; the same rate covers every calendar day.
    start, end = date(2026, 12, 24), date(2026, 12, 29)
    period = OvernightPeriod(start, end, start)
    c = OvernightCoupon("GBP-SONIA", (period,), end, 100, 365)
    result = value_overnight_coupon(c, end, {start: -.01}, {}, today_fixing="historical")
    ql_fraction = ql.Actual365Fixed().yearFraction(ql.Date(24, 12, 2026), ql.Date(29, 12, 2026))
    assert result.accrual_fraction == pytest.approx(ql_fraction, abs=1e-15)
    assert result.amount == pytest.approx(-100 * .01 * ql_fraction, abs=1e-12)


def test_discount_curve_log_growth_rate_kernel():
    discounts = (.98, .96, .94)
    growth = log_discount_growth(discounts)
    assert growth == pytest.approx(log(.98 / .94))
    assert simple_rate_from_log_growth(growth, .5, spread=.001) == pytest.approx(
        growth / .5 + .001)
    with pytest.raises(ValueError, match="at least two positive"):
        log_discount_growth((1.0,))


def test_partial_day_boundary_and_same_day_fixing_policy():
    c = coupon(gearing=2, spread=.001, payer_sign=-1)
    result = value_overnight_coupon(c, MON, {FRI: .03, MON: .04}, {},
                                    today_fixing="historical")
    full = (1 + .03 * 3 / 360) * (1 + .04 / 360) - 1
    assert result.amount == pytest.approx(-1_000_000 * (2 * full + .001 * 4 / 360))
    assert result.accrued_amount == pytest.approx(-1_000_000 * (2 * .03 * 3 / 360 + .001 * 3 / 360))
    assert result.observed_fixings == (FRI, MON)


def test_zero_and_negative_rates_and_eur_basis():
    c = OvernightCoupon("EUR-ESTR", (OvernightPeriod(FRI, MON, FRI),), MON,
                        1_000_000, 360)
    for rate in (0.0, -.01):
        result = value_overnight_coupon(c, MON, {FRI: rate}, {}, today_fixing="projected")
        assert result.amount == pytest.approx(1_000_000 * rate * 3 / 360, abs=1e-10)


def test_missing_fixing_and_projection_are_distinct():
    c = coupon()
    with pytest.raises(ValueError, match="missing historical fixing"):
        value_overnight_coupon(c, MON, {}, {MON: .01}, today_fixing="projected")
    with pytest.raises(ValueError, match="missing projected rate"):
        value_overnight_coupon(c, MON, {FRI: .01}, {}, today_fixing="projected")


@pytest.mark.parametrize("unsupported", [
    {"lookback_days": 1}, {"observation_shift": True},
    {"lockout_days": 1}, {"rate_cutoff_days": 1},
])
def test_unsupported_observation_policy_rejected(unsupported):
    with pytest.raises(ValueError, match="unsupported"):
        coupon(**unsupported)


def test_invalid_period_and_compound_factor_rejected():
    with pytest.raises(ValueError, match="start < end"):
        OvernightPeriod(MON, MON, MON)
    c = coupon()
    with pytest.raises(ValueError, match="compound factor"):
        value_overnight_coupon(c, MON, {FRI: -121.0}, {MON: .01}, today_fixing="projected")
