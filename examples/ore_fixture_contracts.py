"""Small XML constructors for synthetic ORE local-swap example fixtures."""
from xml.etree import ElementTree as ET


def _trade(tid, typ, cp):
    node = ET.Element("Trade", id=tid)
    ET.SubElement(node, "TradeType").text = typ
    envelope = ET.SubElement(node, "Envelope")
    ET.SubElement(envelope, "CounterParty").text = cp
    ET.SubElement(envelope, "NettingSetId").text = cp
    return node


def _local_swap(tid, ccy, index, period, dc, fixed, amount, start, end, pay_fixed, cp):
    trade = _trade(tid, "Swap", cp)
    data = ET.SubElement(trade, "SwapData")
    for is_fixed in (True, False):
        leg = ET.SubElement(data, "LegData")
        for name, value in (("LegType", "Fixed" if is_fixed else "Floating"),
                            ("Payer", str(pay_fixed if is_fixed else not pay_fixed).lower()),
                            ("Currency", ccy)):
            ET.SubElement(leg, name).text = value
        ET.SubElement(ET.SubElement(leg, "Notionals"), "Notional").text = str(amount)
        ET.SubElement(leg, "DayCounter").text = dc
        ET.SubElement(leg, "PaymentConvention").text = "MF"
        if is_fixed:
            fixed_node = ET.SubElement(leg, "FixedLegData")
            ET.SubElement(ET.SubElement(fixed_node, "Rates"), "Rate").text = fixed
        else:
            floating = ET.SubElement(leg, "FloatingLegData")
            ET.SubElement(floating, "Index").text = index
            ET.SubElement(ET.SubElement(floating, "Spreads"), "Spread").text = "0"
        schedule = ET.SubElement(ET.SubElement(leg, "ScheduleData"), "Rules")
        # Explicit shared TARGET payment calendar for cross-border
        # treasury contracts. Index fixing calendars remain native named.
        for name, value in (("StartDate", start), ("EndDate", end),
                            ("Tenor", "6M" if is_fixed else period), ("Calendar", "TARGET"),
                            ("Convention", "MF"), ("TermConvention", "MF"), ("Rule", "Forward")):
            ET.SubElement(schedule, name).text = value
    return trade
