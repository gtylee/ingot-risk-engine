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
from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .conventions import _continuous_day_count_time, _date, _pydate


def _build_source_discount_curve_view(
    market: BuiltMarket,
    currency: str,
    dates: Sequence[date],
    index: str | None = None,
    projection_index: str | None = None,
) -> ContinuousCurveView:
    """Expose an explicitly shared discount/projection curve on continuous time.

    The original QuantLib interpolation knots and their log-linear discount
    interpolation are retained in a pure continuous-time view. The event grid
    is only a set of observations; it never becomes a new set of curve knots.
    The returned view holds no QuantLib handle and does not change the global date.
    """
    currency = currency.upper()
    if currency not in market.discount_curves:
        raise UnsupportedInputError(f"missing discount curve for {currency}")
    if projection_index is not None and index is not None:
        raise ValueError("source view must select one discount or projection role")
    discount_provenance = market.provenance.get(
        f"forward:{projection_index}" if projection_index is not None else f"discount:{currency}")
    if not discount_provenance:
        raise UnsupportedInputError("continuous scenario curve requires explicit raw curve provenance")
    discount_id = discount_provenance.get("curve_id")
    forward_provenance = None
    if index is not None:
        if index not in market.forwarding_curves:
            raise UnsupportedInputError(f"missing forwarding curve for {index}")
        forward_provenance = market.provenance.get(f"forward:{index}")
        if not forward_provenance or discount_id != forward_provenance.get("curve_id"):
            raise UnsupportedInputError("single-curve scenario requires matching discount and forwarding CurveId values")
    if projection_index is not None:
        if projection_index not in market.forwarding_curves or projection_index[:3] != currency:
            raise UnsupportedInputError("named projection curve must match its currency")
        curve = market.forwarding_curves[projection_index]
    else:
        curve = market.discount_curves[currency]
    if index is not None and curve is not market.forwarding_curves[index]:
        raise UnsupportedInputError("discount and forwarding curves must be the same built market object")
    if curve.referenceDate() != _date(market.asof):
        raise ValueError("built curve reference date does not match market asof")
    recipes = {discount_provenance.get("recipe")}
    if forward_provenance is not None:
        recipes.add(forward_provenance.get("recipe"))
    if not recipes.issubset({"direct-zero", "simple-overnight-deposit-ois",
                              "separate-deposit-fra-swap-projection"}):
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
                               tuple(forward_provenance.items()) if forward_provenance else None, day_counter.name(),
                               "LogLinearDiscount", horizon,
                               tuple((_pydate(node[0]), t, df)
                                     for node, (t, df) in zip(nodes, interpolation_knots))))
    curve_provenance = f"market:{discount_id}:{sha256(provenance_payload.encode()).hexdigest()}"
    return ContinuousCurveView(asof, day_counter.name(), "LogLinearDiscount",
                               horizon, curve_provenance, time_from_date, discount_time,
                               interpolation_knots)


def build_continuous_curve_view(
    market: BuiltMarket, currency: str, index: str, dates: Sequence[date]
) -> ContinuousCurveView:
    """Keep the existing single-curve source-clock scenario adapter."""
    return _build_source_discount_curve_view(market, currency, dates, index)


def build_model_clock_discount_views(
    market: BuiltMarket, currencies: Sequence[str], dates: Sequence[date],
    *, model_day_counter: str = "ACT/365F",
) -> dict[str, ModelClockCurveView]:
    """Expose raw discount curves on one ACT/365F model clock.

    Source curve dates, original day counters, interpolation and provenance
    remain attached to each view. A curve's own quoted knot is never moved to
    a nearby model-grid date.
    """
    if canonical_day_counter(model_day_counter) != "ACT/365F":
        raise UnsupportedInputError("shared model curve clock must be ACT/365F")
    dates = tuple(dates)
    names = tuple(str(currency).upper() for currency in currencies)
    if not names or len(set(names)) != len(names):
        raise ValueError("model-clock currencies must be nonempty and unique")
    result = {}
    for currency in names:
        source = _build_source_discount_curve_view(market, currency, dates)
        raw_curve = market.discount_curves[currency]
        dated_knots = tuple((_pydate(node_date), float(df))
                            for node_date, df in raw_curve.nodes())
        result[currency] = ModelClockCurveView(source, dated_knots, model_day_counter)
        for value_date in dates:
            if abs(result[currency].discount_date(value_date)
                   - raw_curve.discount(_date(value_date), False)) > 1e-12:
                raise ValueError("model-clock date mapping fails to recover source curve")
    return result


def build_model_clock_projection_view(
    market: BuiltMarket, index_name: str, dates: Sequence[date],
    *, model_day_counter: str = "ACT/365F",
) -> ModelClockCurveView:
    """Expose one quoted IBOR projection pseudo discount on the model clock.

    This is a deterministic initial-forward input, not a tradable bond curve.
    The source quote role and its dated knots remain distinct from discounting.
    """
    if canonical_day_counter(model_day_counter) != "ACT/365F":
        raise UnsupportedInputError("shared model projection clock must be ACT/365F")
    key = index_name.upper()
    currency = key[:3]
    source = _build_source_discount_curve_view(
        market, currency, tuple(dates), projection_index=key)
    raw_curve = market.forwarding_curves[key]
    dated_knots = tuple((_pydate(node_date), float(df)) for node_date, df in raw_curve.nodes())
    view = ModelClockCurveView(source, dated_knots, model_day_counter)
    for value_date in dates:
        if abs(view.discount_date(value_date) - raw_curve.discount(_date(value_date), False)) > 1e-12:
            raise ValueError("model projection view fails to recover the source curve")
    return view
