"""Strict ORE swap-leg parsing with leg-local historical fixing overrides."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
import json
from math import isfinite
import re
from xml.etree import ElementTree as ET

from ingot.cashflows.ore_swap import SwapLegInput
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.indices import resolve_index
from ingot.adapters.ore_trade_validation import validate_leg


@dataclass(frozen=True)
class OreSwapLegSpec(SwapLegInput):
    """A source-parsed ORE leg carrying the core's explicit resolved terms."""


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


def _payment_lag_days(node: ET.Element, tag: str = "PaymentLag") -> int:
    lag = node.find(f"./{tag}")
    if lag is None:
        return 0
    if list(lag) or lag.attrib:
        raise ValueError(f"unsupported ORE {tag} structure")
    raw = (lag.text or "").strip().upper()
    if not raw:
        return 0
    # ORE tries Period first, then a Natural. Its FixedRateLeg visitor converts
    # day periods directly and week periods to seven business-day lag units;
    # month/year periods cannot be converted to the visitor's Natural.
    match = re.fullmatch(r"(\d+)([DW]?)", raw)
    if match is None:
        raise ValueError(
            f"unsupported ORE {tag} {raw!r}; only non-negative day/week lags are supported"
        )
    length = int(match.group(1))
    return length * 7 if match.group(2) == "W" else length


def _notional_exchange_flag(node: ET.Element, tag: str) -> bool:
    value = node.find(f"./Notionals/Exchanges/{tag}")
    if value is None:
        return False
    if value.attrib or list(value):
        raise ValueError(f"invalid ORE {tag} structure")
    token = (value.text or "").strip().lower()
    if token in {"true", "y", "yes", "1"}:
        return True
    if token in {"false", "n", "no", "0"}:
        return False
    raise ValueError(f"invalid ORE {tag} value {token!r}")


def parse_ore_swap_portfolio(xml: str) -> tuple[OreSwapLegSpec, ...]:
    """Resolve standard ORE swap legs into typed, currency-explicit cashflows."""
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
            validate_leg(copy, allow_payment_delay=True, allow_notional_exchanges=True)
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
            currency = _text(node, "./Currency").upper()
            if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
                raise ValueError("ORE swap leg currency must be a three-letter code")
            schedule = node.find("./ScheduleData/Rules")
            if schedule is None:
                raise ValueError("rule schedule required")
            if (schedule.findtext("./EndOfMonth") or "").strip().lower() not in ("", "false", "n", "0"):
                raise ValueError("end-of-month ORE swap schedule is unsupported")
            if any((schedule.findtext(f"./{name}") or "").strip() for name in ("FirstDate", "LastDate")):
                raise ValueError("ORE swap stub dates are unsupported")
            fixed_rate = float(_text(node, "./FixedLegData/Rates/Rate")) if kind == "Fixed" else None
            index = _text(node, "./FloatingLegData/Index") if kind == "Floating" else None
            index_convention = resolve_index(index) if index is not None else None
            if index_convention is not None and index_convention.currency != currency:
                raise ValueError("ORE swap leg currency does not match its configured index")
            fixing_days = None
            if floating is not None:
                if (floating.findtext("./IsInArrears") or "false").strip().lower() not in ("false", "n", "0"):
                    raise ValueError("in-arrears ORE swap coupons are unsupported")
                raw_fixing_days = (floating.findtext("./FixingDays") or "").strip()
                if raw_fixing_days and not re.fullmatch(r"\d+", raw_fixing_days):
                    raise ValueError("ORE FixingDays must be a non-negative integer")
                fixing_days = int(raw_fixing_days) if raw_fixing_days else None
            initial_exchange = _notional_exchange_flag(node, "NotionalInitialExchange")
            final_exchange = _notional_exchange_flag(node, "NotionalFinalExchange")
            if _notional_exchange_flag(node, "NotionalAmortizingExchange"):
                raise ValueError("ORE notional amortizing exchanges are unsupported")
            spread = float(node.findtext("./FloatingLegData/Spreads/Spread") or 0)
            schedule_calendar = _text(schedule, "./Calendar")
            raw_payment_calendar = (node.findtext("./PaymentCalendar") or "").strip()
            payment_calendar = raw_payment_calendar or schedule_calendar
            terms = ScheduleTerms(
                _date(_text(schedule, "./StartDate")), _date(_text(schedule, "./EndDate")),
                _text(schedule, "./Tenor"), schedule_calendar,
                _text(schedule, "./Convention"), _text(schedule, "./TermConvention"),
                (schedule.findtext("./Rule") or "").strip() or "Forward",
                False, _payment_lag_days(node), payment_calendar,
                _text(node, "./PaymentConvention"), _text(node, "./DayCounter"),
                float(_text(node, "./Notionals/Notional")),
                _text(node, "./Payer").lower() == "true", fixed_rate=fixed_rate,
                index_name=index, spread=spread, fixing_days=fixing_days,
                notional_initial_exchange=initial_exchange,
                notional_final_exchange=final_exchange,
                notional_payment_lag=_payment_lag_days(node, "NotionalPaymentLag"))
            result.append(OreSwapLegSpec(trade_id, number, currency, terms,
                                         tuple(sorted(overrides.items()))))
    if not result:
        raise ValueError("no supported ORE swap legs")
    return tuple(result)


def dated_inputs_from_market_closure(
    closure,
) -> tuple[DatedDiscountCurveInput, dict[str, DatedDiscountCurveInput]]:
    """Adapt the bounded EUR market closure into core dated curve inputs."""
    if (not closure.discount.curve_id or not closure.euribor_6m.curve_id
            or not closure.graph_digest or not closure.source_hashes):
        raise ValueError("identified EUR swap market closure is required")
    source = sha256(json.dumps({"graph": closure.graph_digest,
                               "sources": closure.source_hashes}, sort_keys=True).encode()).hexdigest()
    curves = tuple(DatedDiscountCurveInput(
        closure.asof, snapshot.curve_id,
        f"ore-market:{source}:{snapshot.curve_id}",
        snapshot.day_counter, tuple(snapshot.knots), "LogLinear",
        snapshot.curve_id == closure.discount.curve_id)
        for snapshot in (closure.discount, closure.euribor_6m))
    return curves[0], {"EUR-EURIBOR-6M": curves[1]}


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
