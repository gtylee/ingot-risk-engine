"""Fail closed on ORE trade terms outside the priced domain contract.

ORE legdata.cpp reads dated notionals/rates, gearing, payment lag and notional
exchange fields. This bounded report adapter accepts only constant notionals
with initial/final exchanges and explicit source dates; amortizing and FX reset
terms remain unsupported. ORE fxforward.cpp reads settlement data separately.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET


class UnsupportedTradeTerm(ValueError):
    """A raw trade contains an economic term that INGOT cannot represent."""


def _unsupported(label: str) -> None:
    raise UnsupportedTradeTerm(f"unsupported ORE trade term: {label}")


def _plain_single(
    container: ET.Element | None, tag: str, label: str,
    *, allowed_siblings: frozenset[str] = frozenset(),
) -> None:
    if container is None:
        return
    children = [child for child in container if child.tag not in allowed_siblings]
    if len(children) != 1 or children[0].tag != tag or children[0].attrib:
        _unsupported(label)


def _fields(node: ET.Element, allowed: set[str], label: str) -> None:
    """A parser may read one child while silently losing another or a duplicate."""
    seen: set[str] = set()
    for child in node:
        if child.tag not in allowed or child.tag in seen or child.attrib:
            _unsupported(f"{label} field {child.tag}")
        seen.add(child.tag)


def _false_default(node: ET.Element, tag: str) -> None:
    child = node.find(tag)
    if child is not None and (list(child) or child.attrib or
                              (child.text or "").strip().lower() not in {"false", "n", "0"}):
        _unsupported(tag)


def validate_leg(
    node: ET.Element, *, capfloor: bool = False, allow_payment_delay: bool = False,
    allow_notional_exchanges: bool = False,
) -> None:
    """Check terms that the calling product adapter can represent exactly.

    The general Swap domain has no principal-flow fields, so initial/final
    exchanges remain rejected there. The bounded coupon-report adapter opts in
    because it retains and values those flows explicitly.
    """
    _fields(node, {"LegType", "Payer", "Currency", "Notionals", "DayCounter",
                   "PaymentConvention", "PaymentLag", "NotionalPaymentLag",
                   "PaymentCalendar", "PaymentDates", "PaymentSchedule",
                   "Amortizations", "SettlementData", "ScheduleData",
                   "FixedLegData", "FloatingLegData"}, "LegData")
    for tag in ("PaymentLag", "NotionalPaymentLag"):
        value = node.findtext(tag)
        if allow_payment_delay:
            continue
        if value is not None and value.strip() not in {"", "0", "0D"}:
            _unsupported(tag)
    for tag in ("PaymentCalendar", "PaymentDates", "PaymentSchedule", "Amortizations", "SettlementData"):
        if tag == "PaymentCalendar" and allow_payment_delay:
            calendar = node.find(tag)
            if calendar is not None and (list(calendar) or calendar.attrib):
                _unsupported("PaymentCalendar")
            continue
        if node.find(tag) is not None:
            _unsupported(tag)
    notionals = node.find("Notionals")
    if notionals is not None:
        if any(child.tag not in {"Notional", "Exchanges"} for child in notionals):
            _unsupported("FX reset or unsupported notional fields")
        exchange_nodes = notionals.findall("./Exchanges")
        if len(exchange_nodes) > 1:
            _unsupported("duplicate notional Exchanges blocks")
        if exchange_nodes:
            exchanges = exchange_nodes[0]
            _fields(exchanges, {"NotionalInitialExchange", "NotionalFinalExchange",
                                "NotionalAmortizingExchange"}, "Notionals Exchanges")
            for tag in ("NotionalInitialExchange", "NotionalFinalExchange",
                        "NotionalAmortizingExchange"):
                child = exchanges.find(tag)
                if child is not None and (child.text or "").strip().lower() not in {
                        "true", "false", "y", "n", "yes", "no", "1", "0"}:
                    _unsupported(f"invalid {tag}")
            _false_default(exchanges, "NotionalAmortizingExchange")
            if not allow_notional_exchanges:
                for tag in ("NotionalInitialExchange", "NotionalFinalExchange"):
                    child = exchanges.find(tag)
                    if (child is not None and
                            (child.text or "").strip().lower() not in {
                                "false", "n", "no", "0",
                            }):
                        _unsupported(tag)
        _plain_single(notionals, "Notional", "dated or varying notionals",
                      allowed_siblings=frozenset({"Exchanges"}))
    kind = (node.findtext("LegType") or "").strip().lower()
    if kind == "fixed" and node.find("FloatingLegData") is not None:
        _unsupported("FloatingLegData on fixed leg")
    if kind == "floating" and node.find("FixedLegData") is not None:
        _unsupported("FixedLegData on floating leg")
    schedule = node.find("ScheduleData")
    if schedule is not None:
        _fields(schedule, {"Rules"}, "ScheduleData")
        rules = schedule.find("Rules")
        if rules is not None:
            _fields(rules, {"StartDate", "EndDate", "Tenor", "Calendar", "Convention",
                            "TermConvention", "Rule", "EndOfMonth", "FirstDate", "LastDate"},
                    "ScheduleData Rules")
    if kind == "fixed":
        fixed = node.find("FixedLegData")
        if fixed is not None:
            _fields(fixed, {"Rates"}, "FixedLegData")
        _plain_single(node.find("./FixedLegData/Rates"), "Rate", "dated or varying fixed rates")
    if kind == "floating":
        data = node.find("FloatingLegData")
        if data is None:
            _unsupported("missing FloatingLegData")
        _fields(data, {"Index", "Spreads", "IsInArrears", "FixingDays", "Gearings",
                       "Caps", "Floors", "IsAveraged", "HasSubPeriods", "IncludeSpread"},
                "FloatingLegData")
        # ORE legdata.cpp defaults these switches to false. Explicit false is
        # equivalent; any other reset, fixing, or observation policy is rejected.
        for tag in ("IsAveraged", "HasSubPeriods", "IncludeSpread"):
            _false_default(data, tag)
        for tag in ("Gearings", "Caps", "Floors", "Spreads"):
            group = data.find(tag)
            if group is None:
                continue
            children = list(group)
            expected = {"Gearings": "Gearing", "Caps": "Cap", "Floors": "Floor", "Spreads": "Spread"}[tag]
            if tag == "Gearings":
                if children and (len(children) != 1 or children[0].tag != expected or children[0].attrib
                                 or (not capfloor and (children[0].text or "").strip() not in {"1", "1.0"})):
                    _unsupported("floating gearing")
            elif tag in {"Caps", "Floors"}:
                if children:
                    _unsupported(f"floating leg {tag.lower()}")
            elif children and (len(children) != 1 or children[0].tag != expected or children[0].attrib):
                _unsupported("dated or varying floating spreads")
    if not capfloor and node.find("./ScheduleData/Rules/PaymentDates") is not None:
        _unsupported("schedule payment dates")


def validate_fx_forward(data: ET.Element) -> None:
    """Validate the FX forward source contract, including cash settlement data."""
    if data.attrib:
        _unsupported("FxForwardData attributes")
    allowed = {"ValueDate", "BoughtCurrency", "BoughtAmount", "SoldCurrency",
               "SoldAmount", "Settlement", "SettlementData"}
    seen: set[str] = set()
    for child in data:
        if (child.tag not in allowed or child.tag in seen or child.attrib
                or (child.tag != "SettlementData" and list(child))):
            _unsupported(f"FxForwardData field {child.tag}")
        seen.add(child.tag)
    required = {"ValueDate", "BoughtCurrency", "BoughtAmount", "SoldCurrency", "SoldAmount"}
    if not required.issubset(seen):
        _unsupported("incomplete FxForwardData economics")
    settlement = (data.findtext("Settlement") or "Physical").strip().lower()
    if settlement not in {"physical", "cash"}:
        _unsupported(f"FX Settlement {settlement!r}")
    settlement_data = data.find("SettlementData")
    if settlement_data is not None:
        _fields(settlement_data, {"Currency", "FXIndex", "Date", "Rules"}, "FX SettlementData")
        rules = settlement_data.find("Rules")
        if rules is not None:
            _fields(rules, {"PaymentLag", "PaymentCalendar", "PaymentConvention"},
                    "FX SettlementData Rules")
        if settlement == "cash" and settlement_data.find("FXIndex") is None:
            _unsupported("cash FX settlement without FXIndex")
    elif settlement == "cash":
        _unsupported("cash FX forward without SettlementData")


def validate_fx_swap(data: ET.Element) -> None:
    """Validate the compact physical FX swap fields consumed by ORE FxSwap."""
    if data.attrib:
        _unsupported("FxSwapData attributes")
    allowed = {"NearDate", "FarDate", "NearBoughtCurrency", "NearBoughtAmount",
               "NearSoldCurrency", "NearSoldAmount", "FarBoughtAmount", "FarSoldAmount",
               "Settlement"}
    seen: set[str] = set()
    for child in data:
        if child.tag not in allowed or child.tag in seen or child.attrib or list(child):
            _unsupported(f"FxSwapData field {child.tag}")
        seen.add(child.tag)
    required = allowed - {"Settlement"}
    if not required.issubset(seen):
        _unsupported("incomplete FxSwapData economics")
    settlement = (data.findtext("Settlement") or "Physical").strip().lower()
    if settlement not in {"physical", "cash"}:
        _unsupported(f"FX Swap Settlement {settlement!r}")
