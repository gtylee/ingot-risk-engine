from datetime import date
from math import exp

import QuantLib as ql
import pytest

from ingot.market_builders.curve_views import build_two_node_quantlib_model_view


ASOF = date(2016, 2, 5)
PILLAR = date(2017, 2, 6)
HORIZON = date(2026, 2, 5)


def _curve(day_counter):
    asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    pillar = ql.Date(PILLAR.day, PILLAR.month, PILLAR.year)
    accrual = day_counter.yearFraction(asof, pillar)
    discount = exp(-0.025 * accrual)
    return ql.DiscountCurve((asof, pillar), (1.0, discount), day_counter,
                            ql.TARGET(), ql.LogLinear())


@pytest.mark.parametrize("currency", ["EUR", "GBP"])
def test_curve_view_math_is_currency_agnostic_and_preserves_dated_values(currency):
    source = _curve(ql.Actual360())
    view = build_two_node_quantlib_model_view(
        source, through_date=HORIZON, source_identity=f"{currency}:source:01")
    assert view.source_day_counter == "ACT/360"
    assert view.model_identity != view.source_identity
    for value_date in (ASOF, PILLAR, date(2021, 7, 13), HORIZON):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=0)
        model_time = view.time_from_date(value_date)
        assert view.discount_time(model_time) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=0)


def test_curve_view_rejects_implicit_horizon_and_unsupported_nodes():
    source = _curve(ql.Actual360())
    with pytest.raises(ValueError, match="horizon"):
        build_two_node_quantlib_model_view(
            source, through_date=PILLAR, source_identity="test:source")
    flat = ql.FlatForward(ql.Date(ASOF.day, ASOF.month, ASOF.year), 0.025,
                          ql.Actual360())
    with pytest.raises(ValueError, match="two interpolation nodes"):
        build_two_node_quantlib_model_view(
            flat, through_date=HORIZON, source_identity="test:flat")
