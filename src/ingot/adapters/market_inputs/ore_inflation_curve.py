"""Resolve supported raw ORE monthly inflation curve recipes and inputs."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET
from typing import Mapping

from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import _read_quotes
from ingot.adapters.ore_swap_portfolio import _date, _text
from ingot.cashflows.schedules import _calendar
from ingot.conventions.inflation import inflation_index
from ingot.errors import UnsupportedInputError
from ingot.market.inflation import InflationSeasonality
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.inflation_curve import InflationQuote, build_inflation_curve


def _flag(node, tag, default=False):
    raw = (node.findtext(tag) or str(default)).strip().casefold()
    if raw in {"true", "yes", "y", "1"}:
        return True
    if raw in {"false", "no", "n", "0"}:
        return False
    raise UnsupportedInputError(f"invalid inflation source flag {tag!r}")


def _only(node, allowed):
    fields = [child.tag for child in node]
    if len(fields) != len(set(fields)) or any(tag not in allowed for tag in fields):
        raise UnsupportedInputError(f"unsupported or duplicate inflation source fields in {node.tag}")


def resolve_inflation_definition(root: ET.Element, reference: str) -> ET.Element:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Inflation":
        raise UnsupportedInputError(f"invalid inflation reference {reference!r}")
    rows = [node for node in root.findall("./InflationCurves/InflationCurve")
            if node.findtext("CurveId") == parts[2]]
    if len(rows) != 1:
        raise UnsupportedInputError(f"missing/duplicate inflation curve {reference!r}")
    return rows[0]


def calibrate_ore_inflation_curve(
    *, reference: str, kind: str, configuration: ET.Element, conventions: ET.Element,
    asof: date, market_file: Path, fixings: Mapping[tuple[str, date], float],
    nominal_curves: Mapping[str, DatedCurve], provenance: str, capture_evidence: bool = False,
):
    """Quote/bootstrap only the named source recipe; never read oracle outputs."""
    node = resolve_inflation_definition(configuration, reference)
    _only(node, {"CurveId", "CurveDescription", "Type", "Quotes", "Conventions",
                 "NominalTermStructure", "Calendar", "DayCounter", "Lag", "BaseRate",
                 "Frequency", "Tolerance", "Extrapolation", "Seasonality",
                 "InterpolationMethod", "InterpolationVariable", "UseLastFixingDate"})
    # Fixed-reference monthly curves do not use the calendar to roll asof,
    # but its source convention still needs to be recognized.
    _calendar(_text(node, "Calendar"))
    name = reference.split("/")[1]
    if (kind != _text(node, "Type") or _text(node, "Frequency") != "Monthly"
            or (node.findtext("InterpolationMethod") or "Linear").strip() != "Linear"
            or (node.findtext("InterpolationVariable") or "ZeroRate").strip() != "ZeroRate"
            or _flag(node, "UseLastFixingDate", False)):
        raise UnsupportedInputError("requires monthly, linear raw-rate inflation curve with explicit lag base")
    convention_id = _text(node, "Conventions")
    selected = [c for c in conventions.findall("InflationSwap") if c.findtext("Id") == convention_id]
    if len(selected) != 1:
        raise UnsupportedInputError("missing or duplicate InflationSwap convention")
    conv = selected[0]
    _only(conv, {"Id", "FixCalendar", "FixConvention", "DayCounter", "Index",
                 "Interpolated", "ObservationLag", "AdjustInflationObservationDates",
                 "InflationCalendar", "InflationConvention"})
    if (_text(conv, "Index") != name or _flag(conv, "AdjustInflationObservationDates")
            or any(c.findtext("Id") == name for c in conventions.findall("ZeroInflationIndex"))):
        raise UnsupportedInputError("custom index/adjusted observation conventions are unsupported")
    currency = inflation_index(name).currency().code()
    nominal_ref = _text(node, "NominalTermStructure")
    if nominal_ref not in nominal_curves:
        raise UnsupportedInputError(f"selected inflation nominal curve {nominal_ref!r} is unavailable")
    prefix = ("ZC_INFLATIONSWAP" if kind == "ZC" else "YY_INFLATIONSWAP") + "/RATE/" + name + "/"
    quote_nodes = node.findall("./Quotes/Quote")
    quote_ids = tuple((q.text or "").strip() for q in quote_nodes)
    if (not quote_ids or len(set(quote_ids)) != len(quote_ids)
            or len(quote_nodes) != len(node.find("Quotes"))
            or any(q.attrib or not identifier.startswith(prefix)
                   or len(identifier.split("/")) != 4
                   for q, identifier in zip(quote_nodes, quote_ids))):
        raise UnsupportedInputError("unsupported inflation quote declaration")
    season_node = node.find("Seasonality")
    season_ids = ()
    if season_node is not None:
        _only(season_node, {"BaseDate", "Frequency", "Factors"})
        if _text(season_node, "Frequency") != "Monthly":
            raise UnsupportedInputError("only monthly multiplicative seasonality is supported")
        month_names = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
        first_month = _date(_text(season_node, "BaseDate")).month - 1
        month_names = month_names[first_month:] + month_names[:first_month]
        season_ids = tuple((q.text or "").strip() for q in season_node.findall("./Factors/Factor"))
        if season_ids != tuple(f"SEASONALITY/RATE/MULT/{name}/{month}" for month in month_names):
            raise UnsupportedInputError("ordered monthly multiplicative seasonality quotes are required")
    raw = _read_quotes(market_file, asof, set(quote_ids + season_ids), set())
    season = (InflationSeasonality(_date(_text(season_node, "BaseDate")),
                                  tuple(raw[s] for s in season_ids)) if season_ids else None)
    # ORE passes historical rows to the QL monthly index, which expands each
    # raw observation date over its CPI period. Preserve that mapping, while
    # rejecting conflicting same-month values instead of silently overwriting.
    monthly = {}
    for (index, day), value in fixings.items():
        if index != name or day > asof:
            continue
        month = day.replace(day=1)
        if month in monthly and monthly[month] != value:
            raise UnsupportedInputError(f"conflicting CPI history for {name} in {month}")
        monthly[month] = value
    history = tuple(sorted(monthly.items()))
    clock = _text(node, "DayCounter")
    if clock == "ACT":
        # Pinned ORE parseDayCounter maps ACT to ActualActual(ISDA).
        clock = "ACT/ACT"
    return build_inflation_curve(
        curve_id=reference, index_name=name, currency=currency, asof=asof, kind=kind,
        observation_lag=_text(node, "Lag"), helper_lag=_text(conv, "ObservationLag"),
        day_count=clock, helper_day_count=_text(conv, "DayCounter"),
        helper_calendar=_text(conv, "FixCalendar"), helper_convention=_text(conv, "FixConvention"),
        interpolation="Linear" if _flag(conv, "Interpolated") else "Flat",
        base_rate=float(_text(node, "BaseRate")), accuracy=float(_text(node, "Tolerance")),
        quotes=tuple(InflationQuote(q, q.rsplit("/", 1)[1], raw[q]) for q in quote_ids),
        history=history, nominal_curve=nominal_curves[nominal_ref],
        seasonality=season, extrapolate=_flag(node, "Extrapolation", True), provenance=provenance,
        capture_evidence=capture_evidence,
    )
