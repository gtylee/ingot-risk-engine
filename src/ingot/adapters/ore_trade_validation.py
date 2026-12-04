"""Fail closed on ORE trade terms outside the priced domain contract.

ORE legdata.cpp reads dated notionals/rates, gearing, payment lag and notional
exchange fields. ORE fxforward.cpp reads settlement and settlement data. The
current INGOT domain has no fields for those economic terms.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET


class UnsupportedTradeTerm(ValueError):
    """A raw trade contains an economic term that INGOT cannot represent."""


def _unsupported(label: str) -> None:
    raise UnsupportedTradeTerm(f"unsupported ORE trade term: {label}")


def _plain_single(container: ET.Element | None, tag: str, label: str) -> None:
    if container is None:
        return
    children = list(container)
    if len(children) != 1 or children[0].tag != tag or children[0].attrib:
        _unsupported(label)


def validate_leg(node: ET.Element, *, capfloor: bool = False) -> None:
    """Check fields whose omission would change coupon dates or amounts."""
    for tag in ("PaymentLag", "NotionalPaymentLag"):
        value = node.findtext(tag)
        if value is not None and value.strip() not in {"", "0", "0D"}:
            _unsupported(tag)
    for tag in ("PaymentCalendar", "PaymentDates", "Amortizations", "SettlementData"):
        if node.find(tag) is not None:
            _unsupported(tag)
    notionals = node.find("Notionals")
    if notionals is not None and any(child.tag != "Notional" for child in notionals):
        _unsupported("notional exchanges or FX reset")
    _plain_single(notionals, "Notional", "dated or varying notionals")
    kind = (node.findtext("LegType") or "").strip().lower()
    if kind == "fixed":
        _plain_single(node.find("./FixedLegData/Rates"), "Rate", "dated or varying fixed rates")
    if kind == "floating":
        data = node.find("FloatingLegData")
        if data is None:
            _unsupported("missing FloatingLegData")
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
    """Accept only physical settlement at the stated value date."""
    settlement = (data.findtext("Settlement") or "Physical").strip()
    if settlement.lower() != "physical":
        _unsupported(f"FX Settlement {settlement!r}")
    if data.find("SettlementData") is not None:
        _unsupported("FX SettlementData")
