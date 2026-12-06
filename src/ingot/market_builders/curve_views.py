"""Reusable bounded views of QuantLib discount curves on a model clock."""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite
from hashlib import sha256

import QuantLib as ql

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.scenario_identity import canonical_day_counter


def build_two_node_quantlib_model_view(
    curve: ql.YieldTermStructure,
    *,
    through_date: date,
    source_identity: str,
    model_day_counter: str = "ACT/365F",
) -> ModelClockCurveView:
    """Expose one two-node QuantLib curve on a common model clock and horizon.

    The source curve must have a normalized as-of node and one quoted pillar.
    Its source day count and exact dated knots remain intact; extrapolation is
    enabled only through the caller's explicit `through_date`.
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
        raise ValueError("source direct-zero curve must expose exactly two interpolation nodes")
    qasof, pillar = nodes[0][0], nodes[1][0]
    asof = date(qasof.year(), qasof.month(), qasof.dayOfMonth())
    pillar_date = date(pillar.year(), pillar.month(), pillar.dayOfMonth())
    if (through_date <= asof or pillar_date <= asof
            or pillar_date >= through_date or abs(float(nodes[0][1]) - 1.0) > 1e-12):
        raise ValueError("curve nodes and requested horizon must follow its normalized reference date")
    day_counter = curve.dayCounter()
    source_clock = canonical_day_counter(day_counter.name())
    if source_clock not in {"ACT/360", "ACT/365F"}:
        raise ValueError("model views support ACT/360 and ACT/365F source clocks")
    reference_time = float(day_counter.yearFraction(qasof, qasof))
    pillar_time = float(day_counter.yearFraction(qasof, pillar))
    horizon = float(day_counter.yearFraction(qasof, ql.Date(
        through_date.day, through_date.month, through_date.year)))
    pillar_discount = float(nodes[1][1])
    if (abs(reference_time) > 1e-14 or not isfinite(pillar_time) or pillar_time <= 0
            or not isfinite(horizon) or horizon <= pillar_time or pillar_discount <= 0
            or not isfinite(pillar_discount)):
        raise ValueError("source direct-zero curve clock, horizon, or pillar is invalid")
    provenance = sha256(repr((source_identity, asof, pillar_date, pillar_discount,
                              day_counter.name(), "QuantLibYieldTermStructure", through_date,
                              model_day_counter)).encode()).hexdigest()
    source = ContinuousCurveView(
        asof, day_counter.name(), "QuantLibYieldTermStructure", horizon,
        f"source-curve:{provenance}",
        lambda value_date, ref=asof, counter=day_counter: float(counter.yearFraction(
            ql.Date(ref.day, ref.month, ref.year),
            ql.Date(value_date.day, value_date.month, value_date.year))),
        lambda time, source_curve=curve: float(source_curve.discount(time, True)),
        ((0.0, 1.0), (pillar_time, pillar_discount)),
    )
    dated_knots = tuple((date(node[0].year(), node[0].month(), node[0].dayOfMonth()),
                         float(node[1])) for node in nodes)
    result = ModelClockCurveView(source, dated_knots, model_day_counter)
    for day in (asof, pillar_date, through_date):
        qday = ql.Date(day.day, day.month, day.year)
        if abs(result.discount_date(day) - float(curve.discount(qday, True))) > 1e-12:
            raise ValueError("model view does not recover the source curve at a validation date")
    return result


__all__ = ["build_two_node_loglinear_model_view"]
