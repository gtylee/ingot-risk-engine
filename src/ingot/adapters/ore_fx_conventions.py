"""Resolve raw ORE FX settlement conventions before market kernels run."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.domain import FXForward, Trade
from ingot.errors import UnsupportedInputError
from ingot.market_types import FXSpotConventionSpec


def resolve_fx_spot_convention(path: Path, pair: tuple[str, str]) -> FXSpotConventionSpec:
    root = ET.parse(path).getroot()
    requested = tuple(ccy.upper() for ccy in pair)
    matches = []
    for node in root.findall("./FX"):
        source = (node.findtext("./SourceCurrency") or "").strip().upper()
        target = (node.findtext("./TargetCurrency") or "").strip().upper()
        if {source, target} == set(requested):
            matches.append((node, source, target))
    if len(matches) != 1:
        raise UnsupportedInputError(
            f"FX convention for {requested[0]}/{requested[1]} is missing or ambiguous")
    node, source, target = matches[0]
    identifier = (node.findtext("./Id") or "").strip() or f"{source}-{target}"
    spot_days_text = (node.findtext("./SpotDays") or "").strip()
    try:
        spot_days = int(spot_days_text)
        points_factor = float((node.findtext("./PointsFactor") or "").strip())
    except ValueError as exc:
        raise UnsupportedInputError(
            f"invalid SpotDays or PointsFactor in FX convention {identifier!r}") from exc
    if spot_days < 0 or not (-float("inf") < points_factor < float("inf")):
        raise UnsupportedInputError(
            f"invalid SpotDays or PointsFactor in FX convention {identifier!r}")
    calendar = (node.findtext("./AdvanceCalendar") or "").strip()
    spec = FXSpotConventionSpec(identifier, requested, spot_days, calendar, points_factor)
    _calendar(spec.advance_calendar)
    return spec


def _calendar(name: str) -> ql.Calendar:
    if not name:
        return ql.NullCalendar()
    calendars = []
    for raw in name.split(","):
        key = raw.strip().upper().replace(" ", "")
        if key == "TARGET":
            calendars.append(ql.TARGET())
        elif key in {"UK", "UNITEDKINGDOM"}:
            calendars.append(ql.UnitedKingdom())
        elif key in {"WEEKENDSONLY", "NULL"}:
            calendars.append(ql.NullCalendar())
        else:
            raise UnsupportedInputError(f"unsupported FX advance calendar {raw.strip()!r}")
    result = calendars[0]
    for calendar in calendars[1:]:
        result = ql.JointCalendar(result, calendar, ql.JoinHolidays)
    return result


def resolve_fx_value_date(maturity: date, convention: FXSpotConventionSpec) -> date:
    fixing = ql.Date(maturity.day, maturity.month, maturity.year)
    adjusted = _calendar(convention.advance_calendar).advance(
        fixing, convention.spot_days, ql.Days, ql.Following)
    return date(adjusted.year(), adjusted.month(), adjusted.dayOfMonth())


def resolve_fx_trade_settlements(path: Path, trades: tuple[Trade, ...]) -> dict[str, date]:
    result = {}
    for trade in trades:
        if isinstance(trade, FXForward):
            pair = (trade.bought_currency, trade.sold_currency)
            convention = resolve_fx_spot_convention(path, pair)
            result[trade.trade_id] = resolve_fx_value_date(trade.maturity, convention)
    return result


__all__ = ["resolve_fx_spot_convention", "resolve_fx_value_date",
           "resolve_fx_trade_settlements"]
