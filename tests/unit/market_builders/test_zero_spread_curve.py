from datetime import date

import pytest
import QuantLib as ql

from ingot.market_builders.zero_spread_curve import ZeroSpreadPoint, build_zero_spread_curve


def _date(year, month, day):
    return ql.Date(day, month, year)


def _curve(asof):
    dates = [asof, _date(2029, ql.January, 2), _date(2034, ql.January, 2), _date(2044, ql.January, 2)]
    discounts = [1.0, 0.91, 0.80, 0.59]
    return ql.DiscountCurve(dates, discounts, ql.Actual365Fixed())


def test_zero_spread_quotes_remain_paired_when_input_order_is_shuffled():
    asof = _date(2024, ql.January, 2)
    reference = _curve(asof)
    points = (
        ZeroSpreadPoint(date(2034, 1, 2), 0.013),
        ZeroSpreadPoint(date(2026, 1, 2), -0.007),
        ZeroSpreadPoint(date(2029, 1, 2), 0.004),
    )
    shuffled = build_zero_spread_curve(reference, points)
    ordered = build_zero_spread_curve(reference, tuple(reversed(points)))

    for sample in (
        asof,
        _date(2025, ql.January, 2),
        _date(2026, ql.January, 2),
        _date(2027, ql.July, 2),
        _date(2029, ql.January, 2),
        _date(2032, ql.January, 2),
        _date(2034, ql.January, 2),
    ):
        assert shuffled.discount(sample) == pytest.approx(ordered.discount(sample), abs=1e-14)

    for point in points:
        maturity = ql.Date.from_date(point.maturity)
        reference_zero = reference.zeroRate(
            maturity, ql.Actual365Fixed(), ql.Continuous
        ).rate()
        spread_zero = shuffled.zeroRate(
            maturity, ql.Actual365Fixed(), ql.Continuous
        ).rate()
        assert spread_zero == pytest.approx(reference_zero + point.spread, abs=1e-12)


def test_zero_spread_curve_rejects_invalid_or_ambiguous_nodes():
    asof = _date(2024, ql.January, 2)
    reference = _curve(asof)
    duplicate = (
        ZeroSpreadPoint(date(2029, 1, 2), 0.001),
        ZeroSpreadPoint(date(2029, 1, 2), 0.002),
    )
    with pytest.raises(ValueError, match="maturities must be unique"):
        build_zero_spread_curve(reference, duplicate)
    with pytest.raises(ValueError, match="finite zero-spread points"):
        build_zero_spread_curve(reference, (ZeroSpreadPoint(date(2029, 1, 2), float("nan")),))
    with pytest.raises(ValueError, match="must follow the reference date"):
        build_zero_spread_curve(reference, (ZeroSpreadPoint(date(2024, 1, 2), 0.001),))
