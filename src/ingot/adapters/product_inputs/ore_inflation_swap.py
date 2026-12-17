"""ORE CPI/YY swap contract reader for the supported coupon-only product slice."""
from __future__ import annotations

from copy import deepcopy
from xml.etree import ElementTree as ET

from ingot.adapters.ore_swap_portfolio import _date, _text, _payment_lag_days
from ingot.adapters.ore_trade_validation import validate_leg
from ingot.cashflows.ore_swap import SwapLegInput
from ingot.cashflows.schedules import ScheduleTerms
from ingot.errors import UnsupportedInputError
from ingot.products.inflation_terms import InflationLegContract, InflationSwapContract


def _unique_fields(node: ET.Element, allowed: set[str]) -> None:
    fields = [child.tag for child in node]
    if len(fields) != len(set(fields)) or any(child.attrib or child.tag not in allowed for child in node):
        raise UnsupportedInputError(f"unsupported or duplicate fields in {node.tag}")


def _single_number(node: ET.Element, container: str, child_tag: str, default: float | None = None):
    values = node.findall(f"./{container}")
    if not values and default is not None:
        return default
    if (len(values) != 1 or len(values[0]) != 1
            or values[0][0].tag != child_tag or values[0][0].attrib
            or len(values[0][0])):
        raise UnsupportedInputError(f"only one constant {child_tag} is supported")
    return float(_text(values[0], child_tag))


def _schedule(node: ET.Element, *, index: str | None, spread: float,
              fixing_days: int | None) -> ScheduleTerms:
    rules = node.find("./ScheduleData/Rules")
    if rules is None:
        raise UnsupportedInputError("inflation swap requires a rule-based schedule")
    if any((rules.findtext(tag) or "").strip() for tag in ("FirstDate", "LastDate")):
        raise UnsupportedInputError("inflation swap stub schedules are unsupported")
    end_of_month = (rules.findtext("EndOfMonth") or "").strip().casefold()
    if end_of_month not in {"", "n", "false", "0"}:
        raise UnsupportedInputError("inflation swap end-of-month schedules are unsupported")
    payer = _text(node, "Payer").casefold()
    if payer not in {"true", "false"}:
        raise UnsupportedInputError("inflation swap payer must be true or false")
    calendar = _text(rules, "Calendar")
    return ScheduleTerms(
        start=_date(_text(rules, "StartDate")), end=_date(_text(rules, "EndDate")),
        tenor=_text(rules, "Tenor"), calendar=calendar,
        convention=_text(rules, "Convention"), term_convention=_text(rules, "TermConvention"),
        rule=(rules.findtext("Rule") or "Forward").strip(), end_of_month=False,
        payment_lag=_payment_lag_days(node),
        payment_calendar=(node.findtext("PaymentCalendar") or calendar).strip(),
        payment_convention=_text(node, "PaymentConvention"),
        coupon_day_count=_text(node, "DayCounter"), notional=float(_text(node, "./Notionals/Notional")),
        payer=payer == "true", fixed_rate=0.0 if index is None else None,
        index_name=index, spread=spread, fixing_days=fixing_days,
    )


def _floating_leg(node: ET.Element, trade_id: str, number: int):
    validate_leg(node, allow_payment_delay=True)
    data = node.find("FloatingLegData")
    if data is None or (data.findtext("IsInArrears") or "false").strip().casefold() not in {"false", "n", "0"}:
        raise UnsupportedInputError("inflation swap requires in-advance term IBOR coupons")
    days = (data.findtext("FixingDays") or "").strip()
    if days and not days.isdigit():
        raise UnsupportedInputError("invalid nominal fixing days")
    index = _text(data, "Index")
    spread = _single_number(data, "Spreads", "Spread", default=0.0)
    return SwapLegInput(trade_id, number, _text(node, "Currency"),
                        _schedule(node, index=index, spread=spread, fixing_days=int(days) if days else None))


def _inflation_leg(node: ET.Element, number: int, kind: str):
    data_tag = "CPILegData" if kind == "CPI" else "YYLegData"
    data = node.find(data_tag)
    if data is None or len(node.findall(data_tag)) != 1:
        raise UnsupportedInputError(f"missing or duplicate {data_tag}")
    # Reuse the general leg validator for the common schedule/notional/payment
    # fields. A private copy with a zero fixed rate is validation-only; it is
    # never used for cashflow amounts or to rewrite source XML.
    copy = deepcopy(node)
    copy.remove(copy.find(data_tag))
    copy.find("LegType").text = "Fixed"
    rates = ET.SubElement(ET.SubElement(copy, "FixedLegData"), "Rates")
    ET.SubElement(rates, "Rate").text = "0"
    validate_leg(copy, allow_payment_delay=True)
    if (node.find("NotionalPaymentLag") is not None
            or node.find("PaymentSchedule") is not None):
        raise UnsupportedInputError("inflation notional payment rules are unsupported")
    schedule = _schedule(node, index=None, spread=0.0, fixing_days=None)
    args = dict(leg_number=number, currency=_text(node, "Currency"), kind=kind,
                index_name=_text(data, "Index"), schedule=schedule,
                observation_lag=_text(data, "ObservationLag"),
                interpolation=(data.findtext("Interpolation") or "AsIndex").strip())
    if kind == "CPI":
        _unique_fields(data, {"Index", "Rates", "BaseCPI", "ObservationLag", "Interpolation"})
        args.update(base_cpi=float(_text(data, "BaseCPI")),
                    fixed_rate=_single_number(data, "Rates", "Rate"))
    else:
        _unique_fields(data, {"Index", "FixingDays", "ObservationLag", "Interpolation",
                              "Gearings", "Spreads"})
        days = _text(data, "FixingDays")
        if not days.isdigit():
            raise UnsupportedInputError("YY inflation requires nonnegative fixing days")
        args.update(fixing_days=int(days),
                    gearing=_single_number(data, "Gearings", "Gearing", default=1.0),
                    spread=_single_number(data, "Spreads", "Spread", default=0.0))
    return InflationLegContract(**args)


def read_ore_inflation_swaps(
    xml: str | bytes, *, require_trades: bool = True,
    trade_ids: tuple[str, ...] | None = None,
) -> tuple[InflationSwapContract, ...]:
    """Select original inflation trades from a mixed portfolio, not by trade ID."""
    root = ET.fromstring(xml)
    if root.tag != "Portfolio":
        raise UnsupportedInputError("ORE Portfolio root is required")
    selected = None if trade_ids is None else set(trade_ids)
    if selected is not None and (not selected or "" in selected or len(selected) != len(trade_ids)):
        raise UnsupportedInputError("inflation partition requires unique explicit source trade IDs")
    contracts = []
    for trade in root.findall("Trade"):
        if selected is not None and trade.get("id") not in selected:
            continue
        legs = trade.findall("./SwapData/LegData")
        kinds = [(item.findtext("LegType") or "").strip() for item in legs]
        if not ({"CPI", "YY"} & set(kinds)):
            continue
        if (trade.findtext("TradeType") != "Swap" or len(legs) != 2
                or kinds.count("Floating") != 1 or sum(k in {"CPI", "YY"} for k in kinds) != 1
                or any(child.tag != "LegData" for child in trade.find("SwapData"))):
            raise UnsupportedInputError("supported inflation swap requires exactly one inflation and one floating leg")
        trade_id = trade.get("id") or ""
        inflation = floating = None
        for number, (node, kind) in enumerate(zip(legs, kinds), 1):
            if kind == "Floating":
                floating = _floating_leg(node, trade_id, number)
            else:
                inflation = _inflation_leg(node, number, kind)
        contracts.append(InflationSwapContract(trade_id, inflation, floating))
    ids = {c.trade_id for c in contracts}
    if ((require_trades and not contracts) or len(ids) != len(contracts)
            or (selected is not None and ids != selected)):
        raise UnsupportedInputError("no uniquely identified supported inflation swap trades")
    return tuple(contracts)
