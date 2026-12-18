"""Semantic native quote/zero-node sensitivity binding and shared bump repricing."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import exp, log
from typing import Callable, Mapping

from ingot.conventions.daycounts import year_fraction
from ingot.domain.analytics_request import AnalyticsRequest
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.market.native_recipe_types import NativeCurveRecipe
from ingot.market_graph.planning import MarketDependencyGraph
from ingot.market_graph.types import DependencyEdge, DependencyNode
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.arithmetic import SensitivityResult, bump_and_reprice


def selected_swap_curve_ids(request: AnalyticsRequest) -> frozenset[str]:
    """Resolve the physical discount, projection and bootstrap dependencies."""
    selected = {
        request.market_configuration.discount_curves[leg.currency]
        for trade in request.portfolio.trades for leg in trade.legs
    } | {
        request.market_configuration.projection_curves[leg.index]
        for trade in request.portfolio.trades for leg in trade.legs if leg.leg_type == "float"
    }
    specs = request.market.curves
    graph = MarketDependencyGraph(
        (DependencyNode(spec.curve_id, spec.curve_id, "native-curve", "declared")
         for spec in specs),
        (DependencyEdge(spec.discount_curve_id, spec.curve_id) for spec in specs
         if isinstance(spec, NativeCurveRecipe) and spec.discount_curve_id is not None),
    )
    prerequisites = graph.reverse_dependencies
    pending = list(selected)
    while pending:
        for dependency in prerequisites[pending.pop()]:
            if dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
    return frozenset(selected)


def _base_factor_values(request: AnalyticsRequest,
                        selected: frozenset[str]) -> Mapping[RiskFactorKey, float]:
    specs = {curve.curve_id: curve for curve in request.market.curves}
    asof, result = request.context.asof, {}
    for shift in request.risk.shifts:
        factor = shift.key
        if factor.qualifier not in selected:
            raise ValueError("risk factor must identify a selected native curve or dependency")
        curve = specs[factor.qualifier]
        if factor.kind == "ZERO_RATE" and isinstance(curve, DatedCurve):
            token = factor.coordinate_value("date")
            if (factor.coordinate_type("date") != "date" or len(factor.coordinate) != 1
                    or token is None or date.fromisoformat(token) <= asof):
                raise ValueError("zero-node factor must identify a non-asof explicit curve knot")
            pillar = date.fromisoformat(token)
            if pillar not in dict(curve.knots):
                raise ValueError("zero-node risk pillar is not an explicit native curve knot")
            result[factor] = -log(dict(curve.knots)[pillar]) / year_fraction(curve.day_count, asof, pillar)
        elif factor.kind == "CURVE_QUOTE" and isinstance(curve, NativeCurveRecipe):
            quote_id = factor.coordinate_value("quote")
            if factor.coordinate_type("quote") != "text" or len(factor.coordinate) != 1:
                raise ValueError("raw quote factor must identify one typed quote")
            matches = [quote.rate for quote in curve.quotes if quote.quote_id == quote_id]
            if len(matches) != 1:
                raise ValueError("raw quote risk identity not found on selected recipe")
            result[factor] = matches[0]
        else:
            raise ValueError("risk supports explicit dated zero nodes and recipe quote factors only")
    return result


def _bumped_market(market: MarketInputs, base: Mapping[RiskFactorKey, float],
                   values: Mapping[RiskFactorKey, float]) -> MarketInputs:
    changed = {key: value for key, value in values.items() if value != base[key]}
    curves = []
    for spec in market.curves:
        factors = {key: value for key, value in changed.items() if key.qualifier == spec.curve_id}
        if not factors:
            curves.append(spec)
        elif isinstance(spec, DatedCurve):
            bumped = {date.fromisoformat(key.coordinate_value("date")): value
                      for key, value in factors.items()}
            knots = tuple((day, exp(-bumped[day] * year_fraction(spec.day_count, market.asof, day))
                           if day in bumped else df) for day, df in spec.knots)
            curves.append(replace(spec, knots=knots))
        else:
            bumped = {key.coordinate_value("quote"): value for key, value in factors.items()}
            curves.append(replace(spec, quotes=tuple(
                replace(quote, rate=bumped[quote.quote_id]) if quote.quote_id in bumped else quote
                for quote in spec.quotes)))
    return replace(market, curves=tuple(curves))


def run_native_sensitivity(
    request: AnalyticsRequest, *, base_npv: float,
    price_market: Callable[[MarketInputs], float],
    selected_curve_ids: frozenset[str] | None = None,
) -> SensitivityResult[RiskFactorKey]:
    """Rebuild dependent quote recipes per bumped state, never mutate the base."""
    if request.risk is None:
        raise ValueError("explicit native sensitivity configuration required")
    selected = selected_swap_curve_ids(request) if selected_curve_ids is None else selected_curve_ids
    base = _base_factor_values(request, selected)

    def evaluate(values):
        if values == base:
            return base_npv
        return price_market(_bumped_market(request.market, base, values))

    return bump_and_reprice(base, request.risk.shifts, evaluate,
                            cross_pairs=request.risk.cross_pairs)


__all__ = ["run_native_sensitivity"]
