"""Source closure, physical axes and calibration receipts for quote sensitivity."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from math import isfinite

from ingot.domain.risk_objective import RiskAxis
from ingot.conventions.daycounts import day_counter
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.market.native_recipe_types import NativeCurveCalibration, NativeCurveRecipe
from ingot.numerical.log_discount import PhysicalCurveNodes
from ingot.risk_factors.native_keys import native_quote_definition, native_zero_node_definition
from ingot.risk_factors.types import RiskFactorKey

RESIDUAL_LIMIT = 1e-10


def market_identity(market: MarketInputs) -> str:
    """Exact asof/raw recipe/fixing/provenance identity, independent of curve order."""
    if market.index_conventions:
        raise ValueError("quote Jacobian does not yet bind configured index conventions")
    return sha256(repr((market.asof, tuple(sorted(market.curves, key=lambda c: c.curve_id)),
                        tuple(sorted(market.fixings.items())), market.provenance)).encode()).hexdigest()


def dependency_closure(market: MarketInputs, curve_ids) -> tuple[str, ...]:
    """Select only explicit curves plus their full declared helper dependencies."""
    ids = tuple(curve_ids)
    specs = {c.curve_id: c for c in market.curves}
    if (not ids or any(not isinstance(c, str) or c not in specs for c in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("select unique existing physical curve IDs for quote sensitivity")
    closure = set()
    visiting = set()

    def visit(curve_id):
        if curve_id in visiting:
            raise ValueError("cyclic curve recipe discount dependency")
        if curve_id in closure:
            return
        if curve_id not in specs:
            raise ValueError("missing curve recipe discount dependency")
        visiting.add(curve_id)
        spec = specs[curve_id]
        if isinstance(spec, NativeCurveRecipe) and spec.discount_curve_id is not None:
            dep = specs.get(spec.discount_curve_id)
            if dep is None or dep.currency != spec.currency:
                raise ValueError("curve recipe discount dependency missing or in a different currency")
            visit(spec.discount_curve_id)
        visiting.remove(curve_id)
        closure.add(curve_id)

    for curve_id in ids:
        visit(curve_id)
    return tuple(sorted(closure))


def selected_market(market: MarketInputs, closure: tuple[str, ...]) -> MarketInputs:
    by_id = {c.curve_id: c for c in market.curves}
    return replace(market, curves=tuple(by_id[c] for c in closure))


def affected_curve_ids(market: MarketInputs, quote_curve_id: str) -> frozenset[str]:
    """Dependency direction is raw quote curve -> every downstream bootstrap."""
    affected = {quote_curve_id}
    while True:
        extended = affected | {c.curve_id for c in market.curves
                               if isinstance(c, NativeCurveRecipe) and c.discount_curve_id in affected}
        if extended == affected:
            return frozenset(affected)
        affected = extended


def bump_recipe_quote(market: MarketInputs, key: RiskFactorKey, amount: float) -> MarketInputs:
    """Shift exactly one semantic calibration quote in immutable source inputs."""
    if (not isinstance(key, RiskFactorKey) or key.kind != "CURVE_QUOTE"
            or key.coordinate_type("quote") != "text" or len(key.coordinate) != 1
            or not isfinite(amount)):
        raise ValueError("typed calibration quote identity and finite decimal-rate shift required")
    quote_id = key.coordinate_value("quote")
    found = False
    result = []
    for curve in market.curves:
        if curve.curve_id == key.qualifier and isinstance(curve, NativeCurveRecipe):
            quotes = []
            for quote in curve.quotes:
                if quote.quote_id == quote_id:
                    quotes.append(replace(quote, rate=quote.rate + amount))
                    found = True
                else:
                    quotes.append(quote)
            curve = replace(curve, quotes=tuple(quotes))
        result.append(curve)
    if not found:
        raise ValueError("calibration quote not present in selected recipe")
    return replace(market, curves=tuple(result))


def resolved_axes(market: MarketInputs, built_curves: tuple[DatedCurve, ...],
                  calibrations: tuple[NativeCurveCalibration, ...]):
    """Authenticate output node and input quote identities against QL receipts.

    Built zero-node order agrees with all numerical AAD plans. Quote order is
    actual topological calibration order, then each helper's actual pillar
    order, not an assumed tenor or dictionary order.
    """
    specs = {c.curve_id: c for c in market.curves}
    built = {c.curve_id: c for c in built_curves}
    if (len(built) != len(built_curves) or set(built) != set(specs)
            or any(not isinstance(c, DatedCurve) for c in built_curves)):
        raise ValueError("built closure must contain one dated curve per source specification")
    node_defs, node_values, sources = [], [], []
    for curve_id, curve in sorted(built.items()):
        spec = specs[curve_id]
        if (curve.currency != spec.currency or curve.extrapolate != spec.extrapolate
                or day_counter(curve.day_count).name() != day_counter(spec.day_count).name()):
            raise ValueError("resolved curve properties differ from source recipe")
        if isinstance(spec, DatedCurve) and curve != spec:
            raise ValueError("explicit dependency curve changed during quote bootstrap")
        # Source clocks are the same validated linear calendar-day clocks as
        # the deterministic pricing plan.
        source_identity = curve.resolve(market.asof).source_identity
        geometry = PhysicalCurveNodes(curve_id, curve.currency, curve.day_count, curve.knots,
                                     tuple(range(len(curve.knots))), curve.extrapolate, curve.provenance)
        sources.append((curve_id, source_identity))
        node_values.extend(geometry.zero_rates)
        node_defs.extend(native_zero_node_definition(curve_id, curve.currency, day)
                         for day, _ in curve.knots[1:])
    recipes = {cid: c for cid,c in specs.items() if isinstance(c, NativeCurveRecipe)}
    if not recipes:
        raise ValueError("quote risk requires at least one calibrated curve recipe")
    if (len(calibrations) != len(recipes)
            or any(not isinstance(e, NativeCurveCalibration) for e in calibrations)
            or {e.curve_id for e in calibrations} != set(recipes)):
        raise ValueError("calibration receipt does not cover exactly the selected recipes")
    seen = set(specs) - set(recipes)
    quote_defs, quote_values, quote_pillars, max_residual = [], [], [], 0.0
    sources = tuple(sources)
    source_by_id = dict(sources)
    for entry in calibrations:
        recipe = recipes[entry.curve_id]
        if not isinstance(entry, NativeCurveCalibration) or entry.curve_id in seen:
            raise ValueError("one typed calibration receipt per physical curve required")
        dep = recipe.discount_curve_id
        expected_dep = source_by_id[dep] if dep is not None else None
        if dep is not None and dep not in seen:
            raise ValueError("calibration receipts must retain dependency order")
        if entry.dependency_identity != expected_dep or entry.source_identity != source_by_id[entry.curve_id]:
            raise ValueError("calibration receipt is not bound to selected curve/dependency source")
        expected_identity = sha256(repr((market.asof, recipe, expected_dep)).encode()).hexdigest()
        if built[entry.curve_id].provenance != f"native-quotes:{expected_identity}":
            raise ValueError("built calibration provenance does not describe the raw recipe")
        quotes = {q.quote_id: q for q in recipe.quotes}
        if (len(entry.pillars) != len(quotes) or {p.quote_key for p in entry.pillars} != set(quotes)
                or tuple(p.maturity for p in entry.pillars) != tuple(d for d,_ in built[entry.curve_id].knots[1:])):
            raise ValueError("calibration helper pillars differ from ordered physical zero knots")
        for pillar in entry.pillars:
            q = quotes[pillar.quote_key]
            if pillar.quote != q.rate or not all(isfinite(x) for x in (pillar.quote,pillar.implied_quote,pillar.residual)):
                raise ValueError("calibrated quote differs from raw input coordinate")
            residual = max(abs(pillar.residual), abs(pillar.implied_quote - pillar.quote))
            if residual > RESIDUAL_LIMIT:
                raise ValueError(f"quote residual exceeds Jacobian gate: {entry.curve_id}/{q.quote_id}")
            max_residual = max(max_residual, residual)
            definition = native_quote_definition(entry.curve_id, recipe.currency, q.quote_id)
            quote_defs.append(definition)
            quote_values.append(q.rate)
            quote_pillars.append((definition.key,pillar.maturity))
        seen.add(entry.curve_id)
    return (RiskAxis(tuple(node_defs)), tuple(node_values), sources,
            RiskAxis(tuple(quote_defs)), tuple(quote_values), tuple(quote_pillars), max_residual)
