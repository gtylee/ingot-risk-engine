from datetime import date
from math import exp, log
import random

import QuantLib as ql
import pytest

from ingot.curve_views import curve_fingerprint
from ingot.market_builders.curve_views import (
    build_quantlib_curve_mapping,
    build_two_node_quantlib_model_view,
)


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
        source, role="discount", through_date=HORIZON,
        source_identity=f"{currency}:source:01",
        jump_factors=())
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
            source, role="discount", through_date=PILLAR,
            source_identity="test:source", jump_factors=())
    flat = ql.FlatForward(ql.Date(ASOF.day, ASOF.month, ASOF.year), 0.025,
                          ql.Actual360())
    with pytest.raises(ValueError, match="two interpolation nodes"):
        build_two_node_quantlib_model_view(
            flat, role="discount", through_date=HORIZON, source_identity="test:flat")


def test_multinode_discount_mapping_preserves_off_node_values_and_forward_edges():
    dates = (ASOF, PILLAR, date(2019, 2, 5), date(2022, 2, 5))
    qdates = tuple(ql.Date(day.day, day.month, day.year) for day in dates)
    discounts = (1.0, 0.986, 0.941, 0.872)
    source = ql.DiscountCurve(qdates, discounts, ql.Actual360(), ql.TARGET(), ql.LogLinear())
    horizon = date(2026, 2, 5)
    with pytest.raises(ValueError, match="without explicit extrapolation"):
        build_quantlib_curve_mapping(
            source, role="discount", through_date=horizon, source_identity="multi:discount",
            jump_factors=())

    mapped = build_quantlib_curve_mapping(
        source, role="discount", through_date=horizon, source_identity="multi:discount",
        allow_extrapolation=True, jump_factors=())
    view = mapped.view
    assert mapped.role == "discount"
    assert mapped.snapshot.value_representation == "discount_factor_nodes"
    assert mapped.snapshot.interpolation == "LogLinearDiscount"
    assert mapped.snapshot.source_day_counter == "ACT/360"
    assert view.extrapolation_policy == "explicit-extrapolation-enabled"
    same_curve_projection = build_quantlib_curve_mapping(
        source, role="projection", through_date=horizon, source_identity="multi:discount",
        allow_extrapolation=True, jump_factors=())
    assert same_curve_projection.snapshot.provenance != mapped.snapshot.provenance
    rng = random.Random(17)
    for _ in range(30):
        day = rng.randrange((horizon - ASOF).days + 1)
        value_date = date.fromordinal(ASOF.toordinal() + day)
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)
        model_time = (value_date - ASOF).days / 365.0
        assert view.discount_time(model_time) == pytest.approx(
            source.discount(model_time * 365.0 / 360.0, True), rel=1e-12, abs=1e-14)

    source_times = tuple(ql.Actual360().yearFraction(qdates[0], day) for day in qdates)
    model_scale = 365.0 / 360.0
    first_forward = -log(discounts[1] / discounts[0]) / (source_times[1] - source_times[0]) * model_scale
    last_forward = -log(discounts[-1] / discounts[-2]) / (source_times[-1] - source_times[-2]) * model_scale
    assert view.instantaneous_forward_time(0.0) == pytest.approx(first_forward, abs=2e-9)
    assert view.instantaneous_forward_time(view.horizon) == pytest.approx(last_forward, abs=2e-9)


def test_zero_rate_mapping_keeps_zero_nodes_as_rates_and_projection_role():
    dates = (ASOF, PILLAR, date(2019, 2, 5), date(2022, 2, 5))
    qdates = tuple(ql.Date(day.day, day.month, day.year) for day in dates)
    rates = (0.011, 0.018, 0.027, 0.034)
    source = ql.ZeroCurve(qdates, rates, ql.Actual365Fixed(), ql.TARGET(),
                          ql.Linear(), ql.Continuous, ql.Annual)
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=date(2022, 2, 5),
        source_identity="multi:projection", allow_extrapolation=False, jump_factors=())
    assert mapped.role == "projection"
    assert mapped.snapshot.value_representation == "zero_rate_nodes"
    assert tuple(value for _, value in mapped.snapshot.dated_values) == rates
    assert mapped.snapshot.interpolation == "LinearZeroRate"
    rng = random.Random(41)
    for _ in range(30):
        day = rng.randrange((dates[-1] - ASOF).days + 1)
        value_date = date.fromordinal(ASOF.toordinal() + day)
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate), rel=1e-12, abs=1e-14)
    assert mapped.view.instantaneous_forward_time(0.0) == pytest.approx(
        source.forwardRate(0.0, 1e-6, ql.Continuous, ql.Annual, True).rate(), abs=2e-7)


def test_flat_forward_is_frozen_and_source_mutation_is_rejected():
    quote = ql.SimpleQuote(0.025)
    source = ql.FlatForward(
        ql.Date(ASOF.day, ASOF.month, ASOF.year), ql.QuoteHandle(quote),
        ql.Actual360(), ql.Compounded, ql.Semiannual)
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=HORIZON,
        source_identity="flat:projection")
    before = mapped.view.discount_date(date(2020, 7, 13))
    assert mapped.snapshot.value_representation == "flat_forward_rate"
    assert mapped.snapshot.compounding == "Compounded"
    assert mapped.snapshot.frequency == "Semiannual"
    quote.setValue(0.031)
    assert mapped.view.discount_date(date(2020, 7, 13)) == before
    with pytest.raises(ValueError, match="changed after its snapshot"):
        mapped.assert_source_unchanged(source)
    updated = build_quantlib_curve_mapping(
        source, role="projection", through_date=HORIZON,
        source_identity="flat:projection")
    assert updated.snapshot.provenance != mapped.snapshot.provenance
    assert updated.view.discount_date(date(2020, 7, 13)) < before


def test_piecewise_discount_curve_snapshots_bootstrap_nodes_and_detect_quote_change(historical_curve_asof):
    quote = ql.SimpleQuote(0.025)
    helper = ql.DepositRateHelper(
        ql.QuoteHandle(quote), ql.Period("1Y"), 2, ql.TARGET(),
        ql.ModifiedFollowing, False, ql.Actual360())
    source = ql.PiecewiseLogLinearDiscount(
        historical_curve_asof, [helper], ql.Actual365Fixed())
    horizon = date(2030, 2, 5)
    mapped = build_quantlib_curve_mapping(
        source, role="discount", through_date=horizon,
        source_identity="piecewise:discount", allow_extrapolation=True, jump_factors=())
    day = date(2024, 6, 19)
    qday = ql.Date(day.day, day.month, day.year)
    initial = mapped.view.discount_date(day)
    assert initial == pytest.approx(source.discount(qday, True), rel=1e-12, abs=1e-14)
    quote.setValue(0.03)
    assert mapped.view.discount_date(day) == initial
    with pytest.raises(ValueError, match="changed after its snapshot"):
        mapped.assert_source_unchanged(source)


def test_piecewise_linear_zero_mapping_reconstructs_zero_rate_interpolation(historical_curve_asof):
    helper = ql.DepositRateHelper(
        ql.QuoteHandle(ql.SimpleQuote(0.025)), ql.Period("1Y"), 2,
        ql.TARGET(), ql.ModifiedFollowing, False, ql.Actual360())
    source = ql.PiecewiseLinearZero(
        historical_curve_asof, [helper], ql.Actual365Fixed())
    mapped = build_quantlib_curve_mapping(
        source, role="projection", through_date=date(2025, 2, 5),
        source_identity="piecewise:zero", allow_extrapolation=True, jump_factors=())
    assert mapped.snapshot.value_representation == "zero_rate_nodes"
    assert mapped.snapshot.interpolation == "LinearZeroRate"
    for value_date in (date(2016, 7, 1), date(2019, 5, 14), date(2024, 10, 7)):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)


def test_discount_jump_metadata_preserves_effective_boundary_and_is_frozen():
    qdates = (ql.Date(ASOF.day, ASOF.month, ASOF.year), ql.Date(5, 2, 2020))
    jump_date = date(2017, 2, 5)
    qjump = ql.Date(jump_date.day, jump_date.month, jump_date.year)
    jump_quote = ql.SimpleQuote(0.999)
    source = ql.DiscountCurve(
        qdates, (1.0, 0.94), ql.Actual365Fixed(), ql.TARGET(),
        [ql.QuoteHandle(jump_quote)], [qjump], ql.LogLinear())
    base = ql.DiscountCurve(qdates, (1.0, 0.94), ql.Actual365Fixed(),
                            ql.TARGET(), ql.LogLinear())
    mapped = build_quantlib_curve_mapping(
        source, role="discount", through_date=date(2020, 2, 5),
        source_identity="discount:jump", jump_factors=((jump_date, 0.999),))
    no_metadata = ql.DiscountCurve(
        qdates, (1.0, 0.94), ql.Actual365Fixed(), ql.TARGET(), ql.LogLinear())
    with pytest.raises(ValueError, match="explicit source jump metadata"):
        build_quantlib_curve_mapping(
            no_metadata, role="discount", through_date=date(2020, 2, 5),
            source_identity="discount:unknown-jumps")
    with pytest.raises(ValueError, match="unsupported jumps|jump metadata differs"):
        build_quantlib_curve_mapping(
            source, role="discount", through_date=date(2020, 2, 5),
            source_identity="discount:wrong-jump", jump_factors=((jump_date, 0.998),))

    boundary_dates = (jump_date.fromordinal(jump_date.toordinal() - 1), jump_date,
                      jump_date.fromordinal(jump_date.toordinal() + 1))
    ratios = []
    for value_date in boundary_dates:
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        ratios.append(source.discount(qdate, True) / base.discount(qdate, True))
        assert mapped.view.discount_date(value_date) == pytest.approx(
            source.discount(qdate, True), rel=1e-12, abs=1e-14)
        with pytest.raises(ValueError, match="discrete jumps"):
            mapped.view.instantaneous_forward_date(value_date)
    assert ratios == pytest.approx((1.0, 1.0, 0.999), abs=1e-14)
    with pytest.raises(ValueError, match="discrete jumps"):
        curve_fingerprint(
            mapped.view, (ASOF, jump_date, date(2019, 2, 5)),
            (0.0, (jump_date - ASOF).days / 365.0, (date(2019, 2, 5) - ASOF).days / 365.0))

    frozen_after_jump = mapped.view.discount_date(boundary_dates[-1])
    jump_quote.setValue(0.998)
    assert mapped.view.discount_date(boundary_dates[-1]) == frozen_after_jump
    with pytest.raises(ValueError, match="source curve changed after its snapshot"):
        mapped.assert_source_unchanged(source)


def test_mapping_rejects_spread_curves_and_unknown_roles():
    base = ql.FlatForward(ql.Date(ASOF.day, ASOF.month, ASOF.year), 0.02, ql.Actual365Fixed())
    spread = ql.ZeroSpreadedTermStructure(
        ql.YieldTermStructureHandle(base), ql.QuoteHandle(ql.SimpleQuote(0.001)))
    with pytest.raises(ValueError, match="unsupported or composite"):
        build_quantlib_curve_mapping(
            spread, role="discount", through_date=HORIZON, source_identity="composite")
    with pytest.raises(ValueError, match="explicitly discount or projection"):
        build_quantlib_curve_mapping(
            base, role="other", through_date=HORIZON, source_identity="bad-role")
    actual_actual = ql.DiscountCurve(
        (ql.Date(ASOF.day, ASOF.month, ASOF.year), ql.Date(PILLAR.day, PILLAR.month, PILLAR.year)),
        (1.0, 0.98), ql.ActualActual(ql.ActualActual.ISDA), ql.TARGET())
    with pytest.raises(ValueError, match="ACT/360 and ACT/365F"):
        build_quantlib_curve_mapping(
            actual_actual, role="discount", through_date=HORIZON,
            source_identity="unsupported-clock", jump_factors=())
