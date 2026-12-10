"""Resolve raw ORE FX settlement conventions before market kernels run."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.conventions.calendars import resolve_calendar
from ingot.domain import FXForward, FXSwap, Trade
from ingot.errors import UnsupportedInputError
from ingot.market_types import FXSpotConventionSpec


def resolve_fx_spot_convention(path: Path, pair: tuple[str, str], *,
                               index_name: str | None = None) -> FXSpotConventionSpec:
    root = ET.parse(path).getroot()
    requested = tuple(ccy.upper() for ccy in pair)
    matches: list[tuple[ET.Element, str, str, str]] = []
    for node in root.findall("./FX"):
        source = (node.findtext("./SourceCurrency") or "").strip().upper()
        target = (node.findtext("./TargetCurrency") or "").strip().upper()
        if {source, target} == set(requested):
            identifier = (node.findtext("./Id") or "").strip()
            if not identifier:
                raise UnsupportedInputError("FX convention requires an explicit Id")
            matches.append((node, source, target, identifier))
    if not matches:
        raise UnsupportedInputError(f"FX convention for {requested[0]}/{requested[1]} is missing")

    # ORE getFxIndexConventions first tries the direction-specific generic
    # convention ID, then its inverse. Its pair fallback walks the ordered
    # convention map, so duplicate pair conventions resolve by Id ordering.
    selected = None
    if index_name:
        tokens = index_name.strip().upper().split("-")
        if len(tokens) != 4 or tokens[0] != "FX" or any(len(ccy) != 3 for ccy in tokens[2:]):
            raise UnsupportedInputError(f"invalid FX index name {index_name!r}")
        family = tokens[1]
        if {tokens[2], tokens[3]} != set(requested):
            raise UnsupportedInputError(
                f"FX index {index_name!r} does not match contract currencies {requested[0]}/{requested[1]}")
        for source, target in ((tokens[2], tokens[3]), (tokens[3], tokens[2])):
            identifier = f"FX-{family}-{source}-{target}"
            named = [entry for entry in matches if entry[3] == identifier]
            if len(named) > 1:
                raise UnsupportedInputError(f"duplicate FX convention Id {identifier!r}")
            if named:
                selected = named[0]
                break
    for source, target in (() if selected is not None else (requested, requested[::-1])):
        identifier = f"FX-GENERIC-{source}-{target}"
        named = [entry for entry in matches if entry[3] == identifier]
        if len(named) > 1:
            raise UnsupportedInputError(f"duplicate FX convention Id {identifier!r}")
        if named:
            selected = named[0]
            break
    if selected is None:
        identifiers = [identifier for _node, _source, _target, identifier in matches]
        if len(set(identifiers)) != len(identifiers):
            raise UnsupportedInputError("duplicate FX convention identifiers are ambiguous")
        selected = min(matches, key=lambda entry: entry[3])
    node, source, target, identifier = selected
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
    bdc = (node.findtext("./Convention") or "Following").strip()
    spec = FXSpotConventionSpec(identifier, requested, spot_days, calendar, points_factor, bdc)
    _calendar(spec.advance_calendar)
    return spec


def _calendar(name: str) -> ql.Calendar:
    if not name:
        return ql.NullCalendar()
    calendar = resolve_calendar(name)
    if calendar is None:
        raise UnsupportedInputError(f"unsupported FX advance calendar {name!r}")
    return calendar


def resolve_fx_value_date(maturity: date, convention: FXSpotConventionSpec) -> date:
    fixing = ql.Date(maturity.day, maturity.month, maturity.year)
    adjusted = _calendar(convention.advance_calendar).advance(
        fixing, convention.spot_days, ql.Days, ql.Following)
    return date(adjusted.year(), adjusted.month(), adjusted.dayOfMonth())


def resolve_fx_trade_settlements(path: Path, trades: tuple[Trade, ...]) -> dict[str, date]:
    result = {}
    for parent in trades:
        for trade in (parent.components() if isinstance(parent, FXSwap) else
                      (parent,) if isinstance(parent, FXForward) else ()):
            if trade.payment_date is not None:
                result[trade.trade_id] = trade.payment_date
            else:
                pair = (trade.bought_currency, trade.sold_currency)
                convention = resolve_fx_spot_convention(
                    path, pair, index_name=trade.fixing_index if trade.settlement == "Cash" else None)
                result[trade.trade_id] = resolve_fx_value_date(trade.maturity, convention)
    return result


def resolve_fx_trade_conventions(path: Path, trades: tuple[Trade, ...]) -> dict[str, FXSpotConventionSpec]:
    """Resolve source FX convention terms once, before the market kernel runs."""
    return {
        trade.trade_id: resolve_fx_spot_convention(
            path, (trade.bought_currency, trade.sold_currency),
            index_name=trade.fixing_index if trade.settlement == "Cash" else None)
        for parent in trades
        for trade in (parent.components() if isinstance(parent, FXSwap) else
                      (parent,) if isinstance(parent, FXForward) else ())
    }


__all__ = ["resolve_fx_spot_convention", "resolve_fx_value_date",
           "resolve_fx_trade_settlements", "resolve_fx_trade_conventions"]
