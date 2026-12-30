"""Strict ORE reader for one compounded fixed versus CPI redemption pair."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import _date, _text
from ingot.cashflows.schedules import _calendar, _convention
from ingot.errors import UnsupportedInputError
from ingot.products.zero_coupon_cpi import ZeroCouponCpiContract, _year_counter_fraction


def _fields(node: ET.Element, allowed: set[str]) -> None:
    if node is None:
        raise UnsupportedInputError("required zero-coupon CPI XML section is missing")
    names = [child.tag for child in node]
    if len(names) != len(set(names)) or any(child.tag not in allowed or child.attrib for child in node):
        raise UnsupportedInputError(f"unsupported or duplicate zero-coupon CPI fields in {node.tag}")


def _rate(node: ET.Element, section: str, tag: str) -> float:
    parent = node.find(section)
    if (parent is None or len(parent) != 1 or parent[0].tag != tag
            or parent[0].attrib or len(parent[0])):
        raise UnsupportedInputError(f"zero-coupon CPI requires one constant {tag}")
    return float(_text(parent, tag))


def _notional(node: ET.Element, *, cpi: bool) -> float:
    parent = node.find("Notionals")
    _fields(parent, {"Notional", "Exchanges"})
    rows = parent.findall("Notional") if parent is not None else []
    if len(rows) != 1 or rows[0].attrib or len(rows[0]):
        raise UnsupportedInputError("zero-coupon CPI requires one constant notional")
    exchanges = parent.find("Exchanges")
    if cpi:
        if (exchanges is None or len(exchanges) != 1
                or exchanges[0].tag != "NotionalFinalExchange"
                or (exchanges[0].text or "").strip().casefold() not in {"true", "y", "1"}):
            raise UnsupportedInputError("CPI redemption requires one final notional exchange")
    elif exchanges is not None:
        raise UnsupportedInputError("fixed zero-coupon leg must not exchange principal separately")
    return float((rows[0].text or "").strip())


def _schedule_dates(node: ET.Element) -> tuple[date, date]:
    _fields(node.find("ScheduleData"), {"Rules"})
    rules = node.findall("./ScheduleData/Rules")
    if len(rules) != 1:
        raise UnsupportedInputError("fixed zero-coupon leg requires one rule-based schedule")
    rules = rules[0]
    _fields(rules, {"StartDate", "EndDate", "Tenor", "Calendar", "Convention",
                    "TermConvention", "Rule", "EndOfMonth"})
    if (_text(rules, "Rule") != "Zero"
            or (rules.findtext("EndOfMonth") or "N").strip().casefold() not in {"n", "false", "0"}):
        raise UnsupportedInputError("only non-EOM ORE zero-rule fixed schedules are supported")
    start, end = _date(_text(rules, "StartDate")), _date(_text(rules, "EndDate"))
    calendar = _calendar(_text(rules, "Calendar"))
    schedule = ql.Schedule(
        ql.Date.from_date(start), ql.Date.from_date(end), ql.Period(_text(rules, "Tenor")),
        calendar, _convention(_text(rules, "Convention")),
        _convention(_text(rules, "TermConvention")), ql.DateGeneration.Zero, False)
    if len(schedule) != 2:
        raise UnsupportedInputError("zero-coupon fixed schedule must have exactly one period")
    return date.fromisoformat(schedule[0].ISO()), date.fromisoformat(schedule[1].ISO())


def _cpi_payment(node: ET.Element, *, fixed_start: date, fixed_end_unadjusted: date) -> date:
    _fields(node.find("ScheduleData"), {"Dates"})
    dates = node.findall("./ScheduleData/Dates")
    if len(dates) != 1:
        raise UnsupportedInputError("CPI redemption requires a one-date schedule")
    sched = dates[0]
    _fields(sched, {"Calendar", "Dates"})
    if len(sched.findall("Calendar")) != 1:
        raise UnsupportedInputError("CPI date schedule requires one calendar")
    calendar = _calendar(_text(sched, "Calendar"))
    vals = sched.findall("./Dates/Date")
    _fields(sched.find("Dates"), {"Date"})
    if len(vals) != 1 or vals[0].attrib or len(vals[0]):
        raise UnsupportedInputError("CPI date schedule requires one final date")
    unadjusted = _date((vals[0].text or "").strip())
    data = node.find("CPILegData")
    start = _date(_text(data, "StartDate"))
    if start != fixed_start or unadjusted != fixed_end_unadjusted:
        raise UnsupportedInputError("fixed and CPI redemption schedule endpoints differ")
    return calendar.adjust(ql.Date.from_date(unadjusted), _convention(_text(node, "PaymentConvention"))).to_date()


def read_ore_zero_coupon_cpi_trades(
    xml: str | bytes, *, trade_ids: tuple[str, ...],
) -> tuple[ZeroCouponCpiContract, ...]:
    """Parse only two-leg ZeroCouponFixed/CPI swaps with explicit redemptions."""
    root = ET.fromstring(xml)
    if root.tag != "Portfolio" or not trade_ids or len(set(trade_ids)) != len(trade_ids):
        raise UnsupportedInputError("zero-coupon CPI requires a Portfolio and unique trade IDs")
    trades = {node.get("id"): node for node in root.findall("./Trade")}
    if len(trades) != len(root) or not all(trades) or any(not key or key not in trades for key in trade_ids):
        raise UnsupportedInputError("zero-coupon CPI trade IDs differ from source portfolio")
    result = []
    for trade_id in trade_ids:
        trade = trades[trade_id]
        legs = trade.findall("./SwapData/LegData")
        kinds = [(leg.findtext("LegType") or "").strip() for leg in legs]
        if (trade.findtext("TradeType") != "Swap" or kinds != ["ZeroCouponFixed", "CPI"]
                or len(trade.findall("./SwapData")) != 1
                or any(child.tag != "LegData" for child in trade.find("SwapData"))):
            raise UnsupportedInputError("zero-coupon CPI requires the verified fixed-first and CPI-second redemption pair")
        fixed = next(leg for leg in legs if (leg.findtext("LegType") or "").strip() == "ZeroCouponFixed")
        cpi = next(leg for leg in legs if (leg.findtext("LegType") or "").strip() == "CPI")
        _fields(fixed, {"LegType", "Payer", "Currency", "DayCounter", "PaymentConvention",
                        "Notionals", "ScheduleData", "ZeroCouponFixedLegData"})
        _fields(cpi, {"LegType", "Payer", "Currency", "DayCounter", "PaymentConvention",
                      "Notionals", "ScheduleData", "CPILegData"})
        fixed_data = fixed.find("ZeroCouponFixedLegData")
        cpi_data = cpi.find("CPILegData")
        if fixed_data is None or cpi_data is None:
            raise UnsupportedInputError("zero-coupon fixed and CPI term blocks are required")
        _fields(fixed_data, {"Rates", "Compounding", "SubtractNotional"})
        _fields(cpi_data, {"Index", "Rates", "BaseCPI", "StartDate", "ObservationLag",
                           "Interpolation", "SubtractInflationNotional"})
        fccy, ccy = _text(fixed, "Currency"), _text(cpi, "Currency")
        notional = _notional(fixed, cpi=False)
        if _notional(cpi, cpi=True) != notional or fccy != ccy:
            raise UnsupportedInputError("zero-coupon CPI leg notionals and currency must match")
        if (_text(fixed_data, "Compounding") != "Compounded"
                or (fixed_data.findtext("SubtractNotional") or "true").strip().casefold() not in {"false", "n", "0"}
                or (cpi_data.findtext("SubtractInflationNotional") or "true").strip().casefold() not in {"false", "n", "0"}):
            raise UnsupportedInputError("only compounded full fixed and CPI redemptions are supported")
        if _text(fixed, "DayCounter") != "Year":
            raise UnsupportedInputError("zero-coupon fixed leg requires ORE YearCounter")
        if _text(cpi, "DayCounter") != "ACT/ACT":
            raise UnsupportedInputError("CPI redemption requires the source ACT/ACT day counter")
        if fixed.find("PaymentCalendar") is not None or cpi.find("PaymentCalendar") is not None:
            raise UnsupportedInputError("zero-coupon CPI uses the schedule calendars for payments")
        fixed_start, fixed_end = _schedule_dates(fixed)
        fixed_pay = fixed_end
        fixed_calendar = _calendar(_text(fixed.find("ScheduleData/Rules"), "Calendar"))
        fixed_pay = fixed_calendar.adjust(
            ql.Date.from_date(fixed_pay), _convention(_text(fixed, "PaymentConvention"))).to_date()
        cpi_pay = _cpi_payment(cpi, fixed_start=fixed_start,
                               fixed_end_unadjusted=_date(_text(fixed.find("ScheduleData/Rules"), "EndDate")))
        if cpi_pay != fixed_pay:
            raise UnsupportedInputError("fixed and CPI payment dates must match")
        raw_fixed_payer, raw_cpi_payer = _text(fixed, "Payer").casefold(), _text(cpi, "Payer").casefold()
        if raw_fixed_payer not in {"true", "false"} or raw_cpi_payer not in {"true", "false"}:
            raise UnsupportedInputError("zero-coupon CPI payer flags must be true or false")
        fixed_payer, cpi_payer = raw_fixed_payer == "true", raw_cpi_payer == "true"
        if fixed_payer == cpi_payer:
            raise UnsupportedInputError("fixed and CPI redemption signs must oppose")
        if _rate(cpi_data, "Rates", "Rate") != 1.0:
            raise UnsupportedInputError("CPI redemption multiplier must be one")
        result.append(ZeroCouponCpiContract(
            trade_id, fccy, _text(cpi_data, "Index"), notional,
            _rate(fixed_data, "Rates", "Rate"), _text(fixed_data, "Compounding"),
            int(_year_counter_fraction(fixed_start, fixed_end)),
            fixed_payer, fixed_start, fixed_end, fixed_pay, cpi_payer, cpi_pay,
            float(_text(cpi_data, "BaseCPI")), _text(cpi_data, "ObservationLag"),
            (cpi_data.findtext("Interpolation") or "AsIndex").strip()))
    return tuple(result)
