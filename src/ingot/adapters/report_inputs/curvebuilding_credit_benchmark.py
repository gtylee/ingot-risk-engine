"""Source-bound Benchmark default-curve interpolation for CurveBuilding."""
from __future__ import annotations

from datetime import date
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import _period
from ingot.adapters.report_inputs.curvebuilding_credit_common import read_credit_quotes
from ingot.conventions.daycounts import day_counter
from ingot.credit.term_structures import build_loglinear_benchmark_curve
from ingot.market_types import ResolvedMarketRole


class _BenchmarkSourceError(ValueError):
    pass


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _required(node: ET.Element, field: str, label: str) -> str:
    value = (node.findtext(field) or "").strip()
    if not value:
        raise _BenchmarkSourceError(f"{label} requires {field}")
    return value


def _enabled(node: ET.Element) -> bool:
    raw = (node.findtext("Extrapolation") or "true").strip().casefold()
    if raw not in {"true", "false"}:
        raise _BenchmarkSourceError("invalid Extrapolation flag")
    return raw == "true"


def build_benchmark_series(
    node: ET.Element, *, currency: str, curve_id: str, asof: date,
    grid: tuple[tuple[str, date], ...], yields: Mapping[str, ql.YieldTermStructure],
    pricing_role: ResolvedMarketRole, market_data: bytes,
) -> tuple[float, ...]:
    """Build the ORE Benchmark survival curve from selected yield curves."""
    allowed = {"CurveId", "CurveDescription", "Currency", "Type", "DayCounter", "RecoveryRate",
               "BenchmarkCurve", "SourceCurve", "Pillars", "SpotLag", "Calendar", "Extrapolation",
               "AllowNegativeRates"}
    if {child.tag for child in node} - allowed:
        raise _BenchmarkSourceError("unsupported Benchmark field")
    if node.findtext("Currency", "").strip() != currency:
        raise _BenchmarkSourceError("Benchmark currency differs from selected role")
    negative = (node.findtext("AllowNegativeRates") or "false").strip().casefold()
    if negative not in {"true", "false"} or negative == "true":
        raise _BenchmarkSourceError("negative Benchmark forward rates are not implemented")
    benchmark_ref = _required(node, "BenchmarkCurve", curve_id)
    source_ref = _required(node, "SourceCurve", curve_id)
    selected_yields = {
        reference
        for section in ("YieldCurves", "IndexForwardingCurves")
        for reference in pricing_role.objects[section].values.values()
    }
    if benchmark_ref not in selected_yields or source_ref not in selected_yields:
        raise _BenchmarkSourceError("Benchmark dependencies are not selected in the pricing role")
    if benchmark_ref not in yields or source_ref not in yields:
        raise _BenchmarkSourceError("Benchmark dependency curve was not built")
    for reference in (benchmark_ref, source_ref):
        if _date(yields[reference].referenceDate()) != asof:
            raise _BenchmarkSourceError("Benchmark dependency has a different as-of date")
    raw_pillars = _required(node, "Pillars", curve_id).split(",")
    if not raw_pillars or any(not item.strip() for item in raw_pillars):
        raise _BenchmarkSourceError("Benchmark pillars are empty")
    try:
        periods = tuple(_period(item.strip()) for item in raw_pillars)
    except ValueError as exc:
        raise _BenchmarkSourceError("Benchmark pillar tenor is unsupported") from exc
    calendar_name = _required(node, "Calendar", curve_id)
    calendars = {"TARGET": ql.TARGET(), "UK": ql.UnitedKingdom(),
                 "US": ql.UnitedStates(ql.UnitedStates.Settlement)}
    if calendar_name not in calendars:
        raise _BenchmarkSourceError(f"unsupported Benchmark calendar {calendar_name!r}")
    calendar = calendars[calendar_name]
    try:
        spot_lag = int((node.findtext("SpotLag") or "0").strip())
    except ValueError as exc:
        raise _BenchmarkSourceError("invalid Benchmark SpotLag") from exc
    if spot_lag < 0:
        raise _BenchmarkSourceError("negative Benchmark SpotLag is unsupported")
    spot = calendar.advance(_qdate(asof), spot_lag, ql.Days)
    dates = tuple(_date(calendar.advance(spot, tenor)) for tenor in periods)
    if any(day <= asof for day in dates) or any(right <= left for left, right in zip(dates, dates[1:])):
        raise _BenchmarkSourceError("Benchmark pillars must resolve to increasing future dates")
    recovery = 0.0
    recovery_key = (node.findtext("RecoveryRate") or "").strip()
    if recovery_key:
        recovery = read_credit_quotes(market_data, {recovery_key}, asof)[recovery_key]
        if not 0 <= recovery < 1:
            raise _BenchmarkSourceError("Benchmark recovery is outside [0, 1)")
    extrapolate = _enabled(node)
    curve = build_loglinear_benchmark_curve(
        asof, dates, yields[source_ref], yields[benchmark_ref], recovery,
        day_counter(_required(node, "DayCounter", curve_id)), extrapolate=extrapolate,
    )
    return curve.survival(tuple(day for _, day in grid))


__all__ = ["build_benchmark_series"]
