"""QuantLib-to-INGOT curve view builders."""
from __future__ import annotations

from datetime import date, datetime

import QuantLib as ql

from ingot.curve_views import ModelClockCurveView
from ingot.market_builders.quantlib_curve_mapping import (
    CurveRole, QuantLibCurveMapping, map_quantlib_yield_curve,
)
from ingot.scenario_identity import canonical_day_counter


def build_quantlib_curve_mapping(
    curve: ql.YieldTermStructure,
    *,
    role: CurveRole,
    through_date: date,
    source_identity: str,
    model_day_counter: str = "ACT/365F",
    allow_extrapolation: bool | None = None,
    jump_factors: tuple[tuple[date, float], ...] | None = None,
    interpolation_method: str | None = None,
) -> QuantLibCurveMapping:
    """Build a role-bound immutable view for a supported QuantLib curve."""
    return map_quantlib_yield_curve(
        curve, role=role, through_date=through_date,
        source_identity=source_identity, model_day_counter=model_day_counter,
        allow_extrapolation=allow_extrapolation,
        jump_factors=jump_factors,
        interpolation_method=interpolation_method,
    )


def build_two_node_quantlib_model_view(
    curve: ql.YieldTermStructure,
    *,
    role: CurveRole,
    through_date: date,
    source_identity: str,
    model_day_counter: str = "ACT/365F",
    jump_factors: tuple[tuple[date, float], ...] | None = None,
    interpolation_method: str | None = None,
) -> ModelClockCurveView:
    """Keep the existing two-node adapter contract on an immutable QL snapshot.

    The explicit horizon authorizes extrapolation through that date, matching
    the earlier builder's behavior. New callers should use the role-bound
    ``build_quantlib_curve_mapping`` and choose its extrapolation policy.
    """
    if not isinstance(curve, ql.YieldTermStructure):
        raise TypeError("a QuantLib yield term structure is required")
    if isinstance(through_date, datetime) or not isinstance(through_date, date):
        raise ValueError("through_date must be a calendar date")
    if (not isinstance(source_identity, str) or not source_identity.strip()
            or canonical_day_counter(model_day_counter) != "ACT/365F"):
        raise ValueError("source identity and ACT/365F model clock are required")
    try:
        nodes = tuple(curve.nodes())
    except (AttributeError, RuntimeError) as exc:
        raise ValueError("source curve must expose two interpolation nodes") from exc
    if len(nodes) != 2:
        raise ValueError("source curve must expose exactly two interpolation nodes")
    asof = date(nodes[0][0].year(), nodes[0][0].month(), nodes[0][0].dayOfMonth())
    pillar_date = date(nodes[1][0].year(), nodes[1][0].month(), nodes[1][0].dayOfMonth())
    if (through_date <= asof or pillar_date <= asof or pillar_date >= through_date
            or abs(float(nodes[0][1]) - 1.0) > 1e-12):
        raise ValueError("curve nodes and requested horizon must follow its normalized reference date")
    mapping = map_quantlib_yield_curve(
        curve, role=role, through_date=through_date,
        source_identity=source_identity, model_day_counter=model_day_counter,
        allow_extrapolation=True, jump_factors=jump_factors,
        interpolation_method=interpolation_method,
    )
    return mapping.view


__all__ = ["CurveRole", "QuantLibCurveMapping", "build_quantlib_curve_mapping",
           "build_two_node_quantlib_model_view"]
