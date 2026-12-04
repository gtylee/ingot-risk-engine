"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .conventions import _continuous_day_count_time, _date, _pydate


def build_continuous_curve_view(
    market: BuiltMarket,
    currency: str,
    index: str,
    dates: Sequence[date],
) -> ContinuousCurveView:
    """Expose an explicitly shared discount/projection curve on continuous time.

    The original QuantLib interpolation knots and their log-linear discount
    interpolation are retained in a pure continuous-time view. The event grid
    is only a set of observations; it never becomes a new set of curve knots.
    The returned view holds no QuantLib handle and does not change the global date.
    """
    currency = currency.upper()
    if currency not in market.discount_curves or index not in market.forwarding_curves:
        raise UnsupportedInputError(f"missing discount or forwarding curve for {currency}/{index}")
    discount_provenance = market.provenance.get(f"discount:{currency}")
    forward_provenance = market.provenance.get(f"forward:{index}")
    if not discount_provenance or not forward_provenance:
        raise UnsupportedInputError("continuous scenario curve requires explicit raw curve provenance")
    discount_id = discount_provenance.get("curve_id")
    forward_id = forward_provenance.get("curve_id")
    if not discount_id or discount_id != forward_id:
        raise UnsupportedInputError("single-curve scenario requires matching discount and forwarding CurveId values")
    curve = market.discount_curves[currency]
    if curve is not market.forwarding_curves[index]:
        raise UnsupportedInputError("discount and forwarding curves must be the same built market object")
    if curve.referenceDate() != _date(market.asof):
        raise ValueError("built curve reference date does not match market asof")
    recipes = {discount_provenance.get("recipe"), forward_provenance.get("recipe")}
    if not recipes.issubset({"direct-zero", "simple-overnight-deposit-ois"}):
        raise UnsupportedInputError("continuous scenario adapter supports only log-linear discount curves")
    dates = tuple(dates)
    if not dates or dates[0] != market.asof or any(b <= a for a, b in zip(dates, dates[1:])):
        raise ValueError("scenario curve dates must increase from the market as-of date")
    day_counter = curve.dayCounter()
    day_counter_name = canonical_day_counter(day_counter.name())
    asof = market.asof

    def time_from_date(value_date: date) -> float:
        if isinstance(value_date, datetime) or not isinstance(value_date, date):
            raise ValueError("scenario curve mapping requires calendar dates")
        result = _continuous_day_count_time(asof, value_date, day_counter_name)
        if not isfinite(result) or result < 0:
            raise ValueError("market curve day counter returned an invalid scenario time")
        return result

    times = tuple(time_from_date(value_date) for value_date in dates)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("scenario dates must map to strictly increasing market curve times")
    horizon = float(curve.maxTime())
    if not isfinite(horizon) or horizon <= 0 or times[-1] > horizon + 1e-12:
        raise ValueError("scenario grid exceeds the explicit source-curve horizon")
    nodes = tuple(curve.nodes())
    node_times = tuple(float(t) for t in curve.times())
    if len(nodes) != len(node_times) or not nodes:
        raise ValueError("source curve must expose matching interpolation nodes and times")
    interpolation_knots = tuple((time, float(node[1]))
                                for time, node in zip(node_times, nodes))
    if (abs(interpolation_knots[0][0]) > 1e-14
            or abs(interpolation_knots[0][1] - 1.0) > 1e-12
            or interpolation_knots[-1][0] > horizon + 1e-12
            or any(not isfinite(t) or not isfinite(df) or df <= 0
                   for t, df in interpolation_knots)):
        raise ValueError("source curve interpolation nodes must be finite, positive, and start at P(0)=1")
    for node, (node_time, _discount) in zip(nodes, interpolation_knots):
        if abs(time_from_date(_pydate(node[0])) - node_time) > 1e-12:
            raise ValueError("source curve node date/time differs from its canonical day-counter mapping")
    if abs(interpolation_knots[-1][0] - horizon) > 1e-12:
        raise ValueError("source curve horizon must equal its final interpolation knot")
    node_times = tuple(time for time, _ in interpolation_knots)
    node_log_discounts = tuple(log(discount) for _, discount in interpolation_knots)

    def discount_time(time: float) -> float:
        time = float(time)
        if not isfinite(time) or time < 0 or time > horizon:
            raise ValueError("scenario discount request is outside the explicit source-curve horizon")
        upper = bisect_left(node_times, time)
        if upper < len(node_times) and node_times[upper] == time:
            return interpolation_knots[upper][1]
        if upper == 0 or upper >= len(node_times):
            raise ValueError("scenario discount request is outside the source interpolation nodes")
        lower = upper - 1
        weight = (time - node_times[lower]) / (node_times[upper] - node_times[lower])
        return exp(node_log_discounts[lower]
                   + weight * (node_log_discounts[upper] - node_log_discounts[lower]))

    provenance_payload = repr((discount_id, tuple(discount_provenance.items()),
                               tuple(forward_provenance.items()), day_counter.name(),
                               "LogLinearDiscount", horizon,
                               tuple((_pydate(node[0]), t, df)
                                     for node, (t, df) in zip(nodes, interpolation_knots))))
    curve_provenance = f"market:{discount_id}:{sha256(provenance_payload.encode()).hexdigest()}"
    return ContinuousCurveView(asof, day_counter.name(), "LogLinearDiscount",
                               horizon, curve_provenance, time_from_date, discount_time,
                               interpolation_knots)
