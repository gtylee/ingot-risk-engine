"""Serial shared physical curve preparation for deterministic tensor products."""
from __future__ import annotations

from ingot.conventions.daycounts import year_fraction
from ingot.domain.context import ValuationContext
from ingot.domain.risk_objective import RiskAxis
from ingot.domain.valuation_ir import CurveBinding, ValuationIR
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve, MarketInputs
from ingot.numerical.log_discount import PhysicalCurveNodes
from ingot.risk_factors.native_keys import native_zero_node_factor
from ingot.risk_factors.types import BuiltNodeKey, RiskFactorDefinition


def prepare_physical_curves(context: ValuationContext, market: MarketInputs,
                            configuration_id: str, bindings: tuple[CurveBinding, ...],
                            *, extra_definitions: tuple[RiskFactorDefinition, ...] = ()):
    """Compile selected unique dated curves, preserving role aliases and clocks."""
    if not isinstance(context, ValuationContext) or not isinstance(market, MarketInputs):
        raise TypeError("typed valuation context and market inputs required")
    if context.asof != market.asof:
        raise ValueError("market and valuation dates differ")
    selected = {b.curve_id for b in bindings}
    curves = {c.curve_id: c for c in market.curves}
    definitions, times, rates, sources, geometries = [], [], [], [], {}
    if not selected or not selected <= curves.keys():
        raise ValueError("selected physical curves must be supplied")
    for curve_id in sorted(selected):
        curve = curves[curve_id]
        if not isinstance(curve, DatedCurve):
            raise UnsupportedAnalyticsError("AAD requires explicit dated nodes, not curve-quote risk")
        if any(b.currency != curve.currency for b in bindings if b.curve_id == curve_id):
            raise ValueError("selected curve currency differs from its role")
        positions = (0, *range(len(times) + 1, len(times) + len(curve.knots)))
        geometry = PhysicalCurveNodes(curve_id, curve.currency, curve.day_count, curve.knots,
                                      positions, curve.extrapolate, curve.provenance)
        if geometry.times != tuple(year_fraction(curve.day_count, context.asof, day)
                                   for day, _df in curve.knots[1:]):
            raise ValueError("physical curve node clocks differ from QuantLib convention")
        source_identity = curve.resolve(context.asof).source_identity
        if geometry.source_identity != source_identity:
            raise ValueError("physical curve snapshot differs from resolved native source")
        sources.append((curve_id, source_identity))
        times.extend(geometry.times)
        rates.extend(geometry.zero_rates)
        for day, _discount in curve.knots[1:]:
            definitions.append(RiskFactorDefinition(
                native_zero_node_factor(curve_id, day), "continuous_zero_rate",
                "decimal_rate", curve.currency, "built_curve_node",
                BuiltNodeKey(f"{curve_id}/{day.isoformat()}"),
            ))
        geometries[curve_id] = geometry
    selection = ValuationIR(
        context.asof, context.base_currency, "deterministic_present_value",
        configuration_id, tuple(bindings), tuple(sources),
        RiskAxis(tuple(definitions) + tuple(extra_definitions)),
    )
    return selection, geometries, tuple(times), tuple(rates)
