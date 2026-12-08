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
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.arithmetic import SensitivityResult, bump_and_reprice


def native_zero_node_factor(curve_id: str, pillar: date) -> RiskFactorKey:
    """Continuously compounded zero rate at one explicitly supplied curve knot."""
    if type(pillar) is not date:
        raise ValueError("zero-node pillar must be a calendar date")
    return RiskFactorKey("ZERO_RATE", curve_id, {"date": pillar})


def native_quote_factor(curve_id: str, quote_id: str) -> RiskFactorKey:
    """Raw decimal-rate quote within one explicit curve bootstrap recipe."""
    if not isinstance(quote_id, str) or not quote_id.strip():
        raise ValueError("quote identity is required")
    return RiskFactorKey("CURVE_QUOTE", curve_id, {"quote": quote_id.strip()})


def _base_factor_values(request: AnalyticsRequest) -> Mapping[RiskFactorKey, float]:
    specs = {curve.curve_id: curve for curve in request.market.curves}
    # Only bind risk to curves selected by this portfolio or their transitive
    # bootstrap dependencies, not an unselected similarly named market object.
    selected = {
        request.market_configuration.discount_curves[leg.currency]
        for trade in request.portfolio.trades for leg in trade.legs
    } | {
        request.market_configuration.projection_curves[leg.index]
        for trade in request.portfolio.trades for leg in trade.legs if leg.leg_type == "float"
    }
    pending = list(selected)
    while pending:
        spec = specs[pending.pop()]
        if isinstance(spec, NativeCurveRecipe) and spec.discount_curve_id is not None:
            dependency = spec.discount_curve_id
            if dependency not in specs:
                raise ValueError("missing curve recipe dependency")
            if dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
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
) -> SensitivityResult[RiskFactorKey]:
    """Rebuild dependent quote recipes per bumped state, never mutate the base."""
    if request.risk is None:
        raise ValueError("explicit native sensitivity configuration required")
    base = _base_factor_values(request)

    def evaluate(values):
        if values == base:
            return base_npv
        return price_market(_bumped_market(request.market, base, values))

    return bump_and_reprice(base, request.risk.shifts, evaluate,
                            cross_pairs=request.risk.cross_pairs)


__all__ = ["native_zero_node_factor", "native_quote_factor", "run_native_sensitivity"]
