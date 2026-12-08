
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from math import exp
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.market_builders import IborQuote, build_ibor_snapshot, runtime_ibor_curve
from ingot.market_builders.ibor import SUPPORTED
from ingot.market_graph import BuildContext, CacheInputError, DependencyNode, MarketBuildCache, MarketDependencyGraph, DependencyEdge
from ingot.risk_factors import QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index_dates


PINNED_ORE_INPUT = NATIVE_ROOT / 'Examples/Input'


ASOF = date(2016, 2, 5)


def _discount(ccy: str, rate: float):
    return {"asof": ASOF, "currency": ccy, "day_counter": "A365F",
            "knots": ((ASOF, 1.0), (date(2017, 2, 6), exp(-rate)),
                      (date(2020, 2, 5), exp(-4 * rate)))}


def _quote(index: str, quote_id: str, kind: str, tenor: str, rate: float | None, optional=False):
    factor = RiskFactorKey("INDEX_CURVE", index, {"instrument": kind, "tenor": tenor, "source": quote_id})
    return IborQuote(quote_id, kind, tenor, rate, factor, optional)


def _quotes(months: int, index: str):
    return (_quote(index, "D", "deposit", f"{months}M", 0.02),
            _quote(index, "F", "fra", f"{months}x{2 * months}", 0.022),
            _quote(index, "S", "swap", "2Y", 0.024),
            _quote(index, "SKIP", "swap", "3Y", None, optional=True))


def _registry(quotes, currency: str):
    return RiskFactorRegistry(RiskFactorDefinition(q.factor, "market_rate", "decimal", currency,
                                               "interest_rate", QuoteKey(q.quote_id)) for q in quotes)


@pytest.mark.parametrize("index", ("EUR-EURIBOR-6M", "EUR-EURIBOR-3M", "GBP-LIBOR-3M", "USD-LIBOR-3M"))
def test_dual_curve_helpers_reprice_and_discount_is_distinct(index: str) -> None:
    spec = SUPPORTED[index]
    quotes = _quotes(spec.tenor_months, index)
    registry = _registry(quotes, spec.currency)
    node = DependencyNode("projection", "cfg", "1", "builder", input_keys=("convention", "quotes", "registry_digest", "discount_extrapolate"))
    context = BuildContext(node, ASOF, {"convention": spec, "quotes": quotes, "registry_digest": registry.digest,
                                        "discount_extrapolate": False},
                           {"discount": _discount(spec.currency, 0.015)})
    snapshot = build_ibor_snapshot(context, registry)
    assert snapshot["currency"] == spec.currency
    assert len(snapshot["diagnostics"]) == 3
    assert all(row["pillar_date"] > ASOF for row in snapshot["diagnostics"])
    assert max(abs(row["residual"]) for row in snapshot["diagnostics"]) <= 1e-10
    curve = runtime_ibor_curve(snapshot)
    assert curve.discount(curve.maxDate()) > 0
    assert runtime_ibor_curve(snapshot) is not curve
    assert snapshot["discount_key"]


def test_closed_ibor_profiles_match_pinned_ore_swap_conventions_and_us_uk_holidays():
    if not (PINNED_ORE_INPUT / "conventions.xml").is_file():
        pytest.skip("pinned ORE conventions are unavailable")
    root = ET.parse(PINNED_ORE_INPUT / "conventions.xml").getroot()
    source_profiles = {
        "EUR-EURIBOR-6M": ("EUR-6M-SWAP-CONVENTIONS", "TARGET", "Annual", "30/360"),
        "EUR-EURIBOR-3M": ("EUR-3M-SWAP-CONVENTIONS", "TARGET", "Annual", "30/360"),
        "GBP-LIBOR-3M": ("GBP-3M-SWAP-CONVENTIONS", "UK", "Annual", "A365"),
        "USD-LIBOR-3M": ("USD-3M-SWAP-CONVENTIONS", "US,UK", "Semiannual", "30/360"),
    }
    for index_name, (convention_id, calendar, frequency, day_count) in source_profiles.items():
        source = root.find(f"./Swap[Id='{convention_id}']")
        assert source is not None
        assert SUPPORTED[index_name].calendar == calendar
        assert SUPPORTED[index_name].fixed_frequency == frequency
        assert SUPPORTED[index_name].fixed_day_count == day_count
        assert source.findtext("FixedCalendar") == calendar
        assert source.findtext("FixedFrequency") == frequency
        assert source.findtext("FixedDayCounter") == day_count
        assert source.findtext("Index") == index_name

    import QuantLib as ql
    from ingot.market_builders.ibor import _calendar

    us_only = ql.UnitedStates(ql.UnitedStates.Settlement)
    us_uk = _calendar(SUPPORTED["USD-LIBOR-3M"], ql)
    uk_summer_bank_holiday = ql.Date(29, ql.August, 2016)
    assert not us_only.isHoliday(uk_summer_bank_holiday)
    assert us_uk.isHoliday(uk_summer_bank_holiday)


def test_independent_discount_projection_and_fixing_shocks() -> None:
    spec = SUPPORTED["EUR-EURIBOR-6M"]
    discount_node = DependencyNode("discount", "d", "1", "d", input_keys=("discount_rate",))
    projection_node = DependencyNode("projection", "p", "1", "p", input_keys=("convention", "quotes", "registry_digest", "discount_extrapolate"))
    fixing_node = DependencyNode("fixings", "f", "1", "f", input_keys=("fixing",))
    market_node = DependencyNode("market", "m", "1", "m")
    graph = MarketDependencyGraph((discount_node, projection_node, fixing_node, market_node),
                                  (DependencyEdge("discount", "projection"),
                                   DependencyEdge("projection", "market"),
                                   DependencyEdge("fixings", "market")))
    plan = graph.build_plan(ASOF)
    quotes = _quotes(6, spec.index_name)
    registry = _registry(quotes, "EUR")
    builders = {"discount": lambda ctx: _discount("EUR", ctx.inputs["discount_rate"]),
                "projection": lambda ctx: build_ibor_snapshot(ctx, registry),
                "fixings": lambda ctx: {"fixing": ctx.inputs["fixing"]},
                "market": lambda ctx: {"projection": ctx.prerequisites["projection"],
                                       "fixings": ctx.prerequisites["fixings"]}}
    values = {"discount_rate": 0.015, "convention": spec,
              "quotes": quotes, "registry_digest": registry.digest, "discount_extrapolate": False, "fixing": 0.019}
    cache = MarketBuildCache()
    first = cache.build(plan, values, builders)
    projection_shock = cache.build(plan, dict(values, quotes=(_quote(spec.index_name, "D", "deposit", "6M", 0.021),
                                                       *quotes[1:])), builders)
    assert {r.node_key for r in projection_shock.records if not r.reused} == {"projection", "market"}
    discount_shock = cache.build(plan, dict(values, discount_rate=0.016), builders)
    assert {r.node_key for r in discount_shock.records if not r.reused} == {"discount", "projection", "market"}
    fixing_shock = cache.build(plan, dict(values, fixing=0.02), builders)
    assert {r.node_key for r in fixing_shock.records if not r.reused} == {"fixings", "market"}
    eur_3m = SUPPORTED["EUR-EURIBOR-3M"]
    quotes_3m = _quotes(3, eur_3m.index_name)
    registry_3m = _registry(quotes_3m, "EUR")
    convention_shock = cache.build(plan, dict(values, convention=eur_3m, quotes=quotes_3m,
                                               registry_digest=registry_3m.digest),
                                   dict(builders, projection=lambda ctx: build_ibor_snapshot(ctx, registry_3m)))
    assert {r.node_key for r in convention_shock.records if not r.reused} == {"projection", "market"}
    clean = MarketBuildCache().build(plan, dict(values, discount_rate=0.016), builders)
    assert clean.values == discount_shock.values
    assert clean.semantic_fingerprint == discount_shock.semantic_fingerprint
    assert first.values["discount"] != discount_shock.values["discount"]


def test_hand_deposit_forward_from_bootstrapped_projection_factors() -> None:
    import QuantLib as ql

    spec = SUPPORTED["EUR-EURIBOR-6M"]
    node = DependencyNode("projection", "cfg", "1", "builder")
    quotes = _quotes(6, spec.index_name)
    registry = _registry(quotes, "EUR")
    snapshot = build_ibor_snapshot(BuildContext(node, ASOF,
        {"convention": spec, "quotes": quotes, "registry_digest": registry.digest,
         "discount_extrapolate": False},
        {"discount": _discount("EUR", 0.015)}), registry)
    curve = runtime_ibor_curve(snapshot)
    calendar = ql.TARGET()
    spot = calendar.advance(ql.Date(ASOF.day, ASOF.month, ASOF.year), 2, ql.Days)
    end = calendar.advance(spot, ql.Period(6, ql.Months), ql.ModifiedFollowing)
    hand_rate = (curve.discount(spot) / curve.discount(end) - 1) / ql.Actual360().yearFraction(spot, end)
    assert abs(hand_rate - 0.02) <= 1e-10


def test_optional_missing_duplicate_pillar_and_unresolved_convention_fail() -> None:
    node = DependencyNode("projection", "cfg", "1", "builder")
    spec = SUPPORTED["EUR-EURIBOR-6M"]
    discount = {"discount": _discount("EUR", 0.015)}
    quotes = _quotes(6, spec.index_name)
    registry = _registry(quotes, "EUR")
    duplicates = (_quote(spec.index_name, "D", "deposit", "6M", 0.02),
                  _quote(spec.index_name, "D2", "deposit", "6M", 0.021))
    duplicate_registry = _registry(duplicates, "EUR")
    with pytest.raises(CacheInputError, match="duplicate IBOR pillar"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": spec,
            "quotes": duplicates, "registry_digest": duplicate_registry.digest,
            "discount_extrapolate": False}, discount), duplicate_registry)
    with pytest.raises(CacheInputError, match="required IBOR quote"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": spec,
            "quotes": (_quote(spec.index_name, "D", "deposit", "6M", None),),
            "registry_digest": registry.digest, "discount_extrapolate": False}, discount), registry)
    with pytest.raises(CacheInputError, match="unresolved"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": "EUR-EURIBOR-6M",
            "quotes": quotes, "registry_digest": registry.digest,
            "discount_extrapolate": False}, discount), registry)
    with pytest.raises(CacheInputError, match="registry digest"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": spec,
            "quotes": quotes, "registry_digest": "wrong",
            "discount_extrapolate": False}, discount), registry)


def test_named_euribor_february_end_and_holiday_dates_with_independent_instruments() -> None:
    import QuantLib as ql

    asof = date(2025, 2, 26)
    spec = SUPPORTED["EUR-EURIBOR-6M"]
    quotes = _quotes(6, spec.index_name)
    registry = _registry(quotes, "EUR")
    discount = {"asof": asof, "currency": "EUR", "day_counter": "A365F",
                "knots": ((asof, 1.0), (date(2026, 2, 26), exp(-0.015)),
                          (date(2029, 2, 26), exp(-0.06)))}
    node = DependencyNode("projection", "cfg", "1", "builder")
    snapshot = build_ibor_snapshot(BuildContext(node, asof,
        {"convention": spec, "quotes": quotes, "registry_digest": registry.digest,
         "discount_extrapolate": False}, {"discount": discount}), registry)
    named_dates = resolve_index_dates(spec.index_name, asof)
    assert named_dates.value_date == date(2025, 2, 28)
    assert named_dates.maturity_date == date(2025, 8, 29)
    assert snapshot["diagnostics"][0]["pillar_date"] == named_dates.maturity_date
    holiday = resolve_index_dates(spec.index_name, date(2025, 12, 23))
    assert holiday.value_date == date(2025, 12, 29)

    projection = runtime_ibor_curve(snapshot)
    projection_handle = ql.YieldTermStructureHandle(projection)
    index = ql.Euribor6M(projection_handle)
    start = ql.Date(named_dates.value_date.day, named_dates.value_date.month, named_dates.value_date.year)
    end = index.maturityDate(start)
    deposit_rate = (projection.discount(start) / projection.discount(end) - 1) / index.dayCounter().yearFraction(start, end)
    assert abs(deposit_rate - 0.02) <= 1e-10

    fra_start = index.fixingCalendar().advance(start, ql.Period(6, ql.Months), ql.ModifiedFollowing, True)
    fra_end = index.maturityDate(fra_start)
    fra_rate = (projection.discount(fra_start) / projection.discount(fra_end) - 1) / index.dayCounter().yearFraction(fra_start, fra_end)
    assert abs(fra_rate - 0.022) <= 1e-10

    calendar = ql.TARGET()
    swap_end = calendar.advance(start, ql.Period(2, ql.Years), ql.ModifiedFollowing)
    fixed_schedule = ql.Schedule(start, swap_end, ql.Period(1, ql.Years), calendar,
                                 ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    floating_schedule = ql.Schedule(start, swap_end, ql.Period(6, ql.Months), calendar,
                                    ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
    swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1.0, fixed_schedule, 0.024,
                          day_counter("30/360"), floating_schedule, index, 0.0, index.dayCounter())
    discount_curve = ql.DiscountCurve([ql.Date(d.day, d.month, d.year) for d, _ in discount["knots"]],
                                      [df for _, df in discount["knots"]], ql.Actual365Fixed())
    swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(discount_curve)))
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date(25, 2, 2025)
    try:
        assert abs(swap.fairRate() - 0.024) <= 1e-10
    finally:
        ql.Settings.instance().evaluationDate = old_date


def test_us_30_360_is_distinct_and_discount_extrapolation_is_explicit() -> None:
    import QuantLib as ql

    start, end = ql.Date(28, 2, 2025), ql.Date(31, 3, 2025)
    us = day_counter("30/360").yearFraction(start, end)
    bond = ql.Thirty360(ql.Thirty360.BondBasis).yearFraction(start, end)
    european = day_counter("30E/360").yearFraction(start, end)
    assert us != bond and us != european and bond != european

    spec = SUPPORTED["EUR-EURIBOR-6M"]
    quotes = _quotes(6, spec.index_name)
    registry = _registry(quotes, "EUR")
    short_discount = {"asof": ASOF, "currency": "EUR", "day_counter": "A365F",
                      "knots": ((ASOF, 1.0), (date(2017, 2, 6), exp(-0.015)))}
    node = DependencyNode("projection", "cfg", "1", "builder")
    base = {"convention": spec, "quotes": quotes, "registry_digest": registry.digest}
    with pytest.raises(CacheInputError, match="horizon"):
        build_ibor_snapshot(BuildContext(node, ASOF, dict(base, discount_extrapolate=False),
                                         {"discount": short_discount}), registry)
    extended = build_ibor_snapshot(BuildContext(node, ASOF, dict(base, discount_extrapolate=True),
                                                {"discount": short_discount}), registry)
    assert len(extended["diagnostics"]) == 3
