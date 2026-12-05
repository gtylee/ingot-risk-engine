"""Strict ORE swap-leg parsing with leg-local historical fixing overrides."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from xml.etree import ElementTree as ET

from ingot.cashflows.schedules import ScheduleTerms
from ingot.adapters.ore_trade_validation import validate_leg


@dataclass(frozen=True)
class OreSwapLegSpec:
    trade_id: str
    leg_number: int
    terms: ScheduleTerms
    historical_overrides: tuple[tuple[date, float], ...]


def _date(value: str) -> date:
    for pattern in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            pass
    raise ValueError(f"invalid ORE date {value!r}")


def _text(node: ET.Element, path: str) -> str:
    value = node.findtext(path)
    if value is None or not value.strip():
        raise ValueError(f"missing {path}")
    return value.strip()


def parse_ore_swap_portfolio(xml: str) -> tuple[OreSwapLegSpec, ...]:
    root = ET.fromstring(xml)
    if root.tag != "Portfolio":
        raise ValueError("Portfolio root required")
    result = []
    for trade in root.findall("./Trade"):
        trade_id = trade.get("id")
        if not trade_id or _text(trade, "./TradeType") != "Swap":
            raise ValueError("named Swap trade required")
        legs = trade.findall("./SwapData/LegData")
        if len(legs) != 2:
            raise ValueError("a supported ORE swap needs two legs")
        for number, node in enumerate(legs, 1):
            kind = _text(node, "./LegType")
            if kind not in ("Fixed", "Floating"):
                raise ValueError("unsupported ORE swap leg type")
            if _text(node, "./Payer").lower() not in ("true", "false"):
                raise ValueError("Payer must be true or false")
            copy = deepcopy(node)
            floating_copy = copy.find("./FloatingLegData")
            if floating_copy is not None:
                override_copy = floating_copy.find("./HistoricalFixings")
                if override_copy is not None:
                    floating_copy.remove(override_copy)
            validate_leg(copy)
            floating = node.find("./FloatingLegData")
            overrides = {}
            if floating is not None:
                containers = floating.findall("./HistoricalFixings")
                if len(containers) > 1:
                    raise ValueError("duplicate HistoricalFixings container")
                if containers:
                    for child in containers[0]:
                        if child.tag != "Fixing" or set(child.attrib) != {"fixingDate"} or not child.text:
                            raise ValueError("invalid leg historical fixing")
                        day = _date(child.attrib["fixingDate"])
                        value = float(child.text)
                        if day in overrides or not isfinite(value):
                            raise ValueError("duplicate or nonfinite leg historical fixing")
                        overrides[day] = value
            if _text(node, "./Currency") != "EUR":
                raise ValueError("supported ORE swap leg currency must be EUR")
            schedule = node.find("./ScheduleData/Rules")
            if schedule is None:
                raise ValueError("rule schedule required")
            if (schedule.findtext("./EndOfMonth") or "").strip().lower() not in ("", "false", "n", "0"):
                raise ValueError("end-of-month ORE swap schedule is unsupported")
            if any((schedule.findtext(f"./{name}") or "").strip() for name in ("FirstDate", "LastDate")):
                raise ValueError("ORE swap stub dates are unsupported")
            fixed_rate = float(_text(node, "./FixedLegData/Rates/Rate")) if kind == "Fixed" else None
            index = _text(node, "./FloatingLegData/Index") if kind == "Floating" else None
            if index is not None and index not in ("EUR-EURIBOR-6M", "EUR-EONIA"):
                raise ValueError("unsupported EUR ORE swap floating index")
            if floating is not None:
                if (floating.findtext("./IsInArrears") or "false").strip().lower() not in ("false", "n", "0"):
                    raise ValueError("in-arrears ORE swap coupons are unsupported")
                fixing_days = (floating.findtext("./FixingDays") or "").strip()
                if index == "EUR-EURIBOR-6M" and fixing_days not in ("", "2"):
                    raise ValueError("EURIBOR6M fixing lag differs from named index")
                if index == "EUR-EONIA" and fixing_days not in ("", "0"):
                    raise ValueError("EONIA fixing lag is unsupported")
            spread = float(node.findtext("./FloatingLegData/Spreads/Spread") or 0)
            terms = ScheduleTerms(
                _date(_text(schedule, "./StartDate")), _date(_text(schedule, "./EndDate")),
                _text(schedule, "./Tenor"), _text(schedule, "./Calendar"),
                _text(schedule, "./Convention"), _text(schedule, "./TermConvention"),
                _text(schedule, "./Rule"), False, 0, _text(schedule, "./Calendar"),
                _text(node, "./PaymentConvention"), _text(node, "./DayCounter"),
                float(_text(node, "./Notionals/Notional")),
                _text(node, "./Payer").lower() == "true", fixed_rate=fixed_rate,
                index_name=index, spread=spread)
            result.append(OreSwapLegSpec(trade_id, number, terms, tuple(sorted(overrides.items()))))
    if not result:
        raise ValueError("no supported ORE swap legs")
    return tuple(result)


def parse_global_fixings(text: str) -> dict[tuple[str, date], float]:
    result = {}
    for line in text.splitlines():
        content = line.partition("#")[0].split()
        if not content:
            continue
        if len(content) != 3:
            raise ValueError("global fixing row must have date, index, value")
        day, name, raw = content
        key = (name, _date(day))
        value = float(raw)
        if key in result or not isfinite(value):
            raise ValueError("duplicate or nonfinite global fixing")
        result[key] = value
    return result
