from datetime import date, timedelta
from math import exp
from types import SimpleNamespace

import pytest
import QuantLib as ql

from ingot.adapters.risk_inputs.ore_offset_market import (
    OreOffsetCurve, OreOffsetMarketState,
)
from ingot.sensitivity.types import UnsupportedSensitivityError


def _curve(role, key, kind, ratios):
    asof = date(2026, 1, 1)
    return OreOffsetCurve(
        role, key, "Yield/Shared/Curve", kind,
        (asof, asof + timedelta(days=365), asof + timedelta(days=730)),
        (0.0, 1.0, 2.0), ratios,
    )


def test_offset_state_keeps_discount_and_index_roles_distinct_for_same_reference():
    discount = _curve("DiscountingCurves", "EUR", "discount", (0.0, -0.01, -0.03))
    index = _curve("IndexForwardingCurves", "EUR-EURIBOR-6M", "discount", (0.0, -0.04, -0.02))
    state = OreOffsetMarketState.from_curves(discount.dates[0], (discount, index))

    assert state.apply(role="DiscountingCurves", market_key="EUR",
                       object_reference=discount.object_reference,
                       base_values=(1.0, 0.95, 0.9), times=(0.0, 1.0, 2.0)) == pytest.approx(
                           (1.0, 0.95 * exp(-0.01), 0.9 * exp(-0.03)))
    assert state.apply(role="IndexForwardingCurves", market_key="EUR-EURIBOR-6M",
                       object_reference=index.object_reference,
                       base_values=(1.0, 0.95, 0.9), times=(0.0, 1.0, 2.0)) == pytest.approx(
                           (1.0, 0.95 * exp(-0.04), 0.9 * exp(-0.02)))
    with pytest.raises(UnsupportedSensitivityError, match="absent"):
        state.curve(role="IndexForwardingCurves", market_key="EUR",
                    object_reference=discount.object_reference)


def test_coarse_ratio_interpolation_and_flat_zero_survival_extrapolation():
    credit = _curve("DefaultCurves", "CPTY_A", "survival", (0.0, -0.02, -0.08))
    discount = _curve("DiscountingCurves", "EUR", "discount", (0.0, -0.02, -0.08))

    assert credit.log_ratio_at(0.5) == pytest.approx(-0.01)
    assert credit.ratio_at(3.0) == pytest.approx(exp(-0.12))
    assert discount.ratio_at(3.0) == pytest.approx(exp(-0.14))


def test_offset_curve_rejects_non_unit_asof_anchor():
    with pytest.raises(ValueError, match="coarse grid"):
        _curve("DiscountingCurves", "EUR", "discount", (0.001, -0.01, -0.03))


def test_offset_term_structure_sampler_captures_spreaded_to_source_ratio():
    asof = date(2026, 1, 1)

    def curve(rate):
        def discount(qdate):
            days = qdate - ql.Date.from_date(asof)
            return exp(-rate * days / 365.0)
        return SimpleNamespace(discount=discount)

    sampled = OreOffsetCurve.from_term_structures(
        role="DiscountingCurves", market_key="EUR", object_reference="Yield/EUR/SHARED",
        kind="discount", dates=(asof, asof + timedelta(days=365), asof + timedelta(days=730)),
        times=(0.0, 1.0, 2.0), source_curve=curve(0.02), spreaded_curve=curve(0.021),
    )

    assert sampled.log_ratios == pytest.approx((0.0, -0.001, -0.002))


def test_materialized_discount_curve_preserves_source_curve_nodes():
    asof = date(2026, 1, 1)
    source_dates = (ql.Date(1, 1, 2026), ql.Date(1, 1, 2027),
                    ql.Date(1, 1, 2028), ql.Date(1, 1, 2029))
    source = ql.DiscountCurve(source_dates, (1.0, 0.97, 0.91, 0.86), ql.Actual365Fixed())
    offset = OreOffsetCurve(
        "DiscountingCurves", "USD", "Yield/USD/Source", "discount",
        (asof, date(2028, 1, 1)), (0.0, 2.0), (0.0, -0.02),
    )

    materialized = offset.materialize_discount_curve(
        source, (asof, date(2026, 7, 1), date(2028, 7, 1)),
    )

    assert tuple(materialized.dates()) == tuple(sorted(set((
        *source_dates, ql.Date(1, 7, 2026), ql.Date(1, 7, 2028), ql.Date(1, 1, 2028),
    ))))
    for day in source_dates[1:]:
        source_df = source.discount(day)
        time = ql.Actual365Fixed().yearFraction(source_dates[0], day)
        assert materialized.discount(day) == pytest.approx(
            source_df * offset.ratio_at(time), abs=1e-12)


def test_offset_role_enforces_curve_semantics():
    with pytest.raises(ValueError, match="coarse grid"):
        _curve("DefaultCurves", "CPTY_A", "discount", (0.0, -0.01, -0.03))
