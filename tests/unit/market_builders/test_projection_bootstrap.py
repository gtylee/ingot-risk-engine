from datetime import date
from math import exp

import pytest

from ingot.market_builders import IborQuote, build_ibor_snapshot, runtime_ibor_curve
from ingot.market_builders.ibor import SUPPORTED
from ingot.market_graph import BuildContext, CacheInputError, DependencyNode, MarketBuildCache, MarketDependencyGraph, DependencyEdge
from ingot.risk_factors import QuoteKey, RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry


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
    node = DependencyNode("projection", "cfg", "1", "builder", input_keys=("convention", "quotes", "registry_digest"))
    context = BuildContext(node, ASOF, {"convention": spec, "quotes": quotes, "registry_digest": registry.digest},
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


def test_independent_discount_projection_and_fixing_shocks() -> None:
    spec = SUPPORTED["EUR-EURIBOR-6M"]
    discount_node = DependencyNode("discount", "d", "1", "d", input_keys=("discount_rate",))
    projection_node = DependencyNode("projection", "p", "1", "p", input_keys=("convention", "quotes", "registry_digest"))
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
              "quotes": quotes, "registry_digest": registry.digest, "fixing": 0.019}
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
        {"convention": spec, "quotes": quotes, "registry_digest": registry.digest},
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
            "quotes": duplicates, "registry_digest": duplicate_registry.digest}, discount), duplicate_registry)
    with pytest.raises(CacheInputError, match="required IBOR quote"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": spec,
            "quotes": (_quote(spec.index_name, "D", "deposit", "6M", None),),
            "registry_digest": registry.digest}, discount), registry)
    with pytest.raises(CacheInputError, match="unresolved"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": "EUR-EURIBOR-6M",
            "quotes": quotes, "registry_digest": registry.digest}, discount), registry)
    with pytest.raises(CacheInputError, match="registry digest"):
        build_ibor_snapshot(BuildContext(node, ASOF, {"convention": spec,
            "quotes": quotes, "registry_digest": "wrong"}, discount), registry)
