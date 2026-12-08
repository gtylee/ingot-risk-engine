"""Resolve configured inflation and nominal shift axes and par alignment dates."""
from __future__ import annotations

from math import isfinite

import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import _text
from ingot.adapters.risk_inputs.ore_inflation_risk_types import InflationShift
from ingot.cashflows.schedules import _calendar, _convention
from ingot.errors import UnsupportedInputError


_SECTIONS = {
    "DiscountCurve": ("DiscountCurves", "DiscountCurve", "ccy"),
    "IndexCurve": ("IndexCurves", "IndexCurve", "index"),
    "ZeroInflationCurve": ("ZeroInflationIndexCurves", "ZeroInflationIndexCurve", "index"),
    "YoYInflationCurve": ("YYInflationIndexCurves", "YYInflationIndexCurve", "index"),
    "FXSpot": ("FxSpots", "FxSpot", "ccypair"),
}


def _shift_node(root, family, name):
    section, tag, attr = _SECTIONS[family]
    nodes = [n for n in root.findall(f"./{section}/{tag}") if n.get(attr) == name]
    if len(nodes) != 1:
        raise UnsupportedInputError(f"missing or duplicate {family} shift for {name!r}")
    return nodes[0]


def _resolve_shift(root, family, name, template):
    node = _shift_node(root, family, name)
    def select(tag, default=None):
        rows = node.findall(tag)
        selected = [n for n in rows if n.get("key") == template] if template else []
        if not selected:
            selected = [n for n in rows if n.get("key") is None]
        if len(selected) > 1 or not selected and default is None:
            raise UnsupportedInputError(f"missing or duplicate shift {tag} for {name!r}")
        return selected[0].text.strip() if selected else default
    kind, scheme = select("ShiftType").casefold(), select("ShiftScheme", "Forward").casefold()
    size = float(select("ShiftSize"))
    tenors = ("spot",) if family == "FXSpot" else tuple(
        t.strip() for t in _text(node, "ShiftTenors").split(","))
    if (kind not in ({"absolute", "relative"} if family == "FXSpot" else {"absolute"})
            or scheme != "forward" or not isfinite(size) or size <= 0 or not tenors
            or len(set(tenors)) != len(tenors)
            or any(not t for t in tenors)):
        raise UnsupportedInputError("inflation direct risk requires forward absolute curve shifts")
    return InflationShift(family, name, tenors, size, kind, scheme)


def _aligned_inflation_dates(curve, node, conventions, tenors):
    """Resolve the supported ZIS/YYS par-alignment maturity dates."""
    par = node.find("ParConversion")
    if par is None:
        raise UnsupportedInputError("aligned inflation grid requires par instruments")
    instrument = "ZIS" if curve.kind == "ZC" else "YYS"
    instruments = tuple(x.strip() for x in _text(par, "Instruments").split(","))
    candidates = [c.text.strip() for c in par.findall("./Conventions/Convention")
                  if c.get("id") == instrument]
    if instruments != (instrument,) * len(tenors) or len(candidates) != 1:
        raise UnsupportedInputError("aligned inflation supports only ZIS/YYS source par helpers")
    configs = [c for c in conventions.findall("InflationSwap") if c.findtext("Id") == candidates[0]]
    if len(configs) != 1:
        raise UnsupportedInputError("unresolved inflation par convention")
    conv = configs[0]
    supported = {"Id", "Index", "DayCounter", "FixCalendar", "FixConvention",
                 "ObservationLag", "Interpolated", "AdjustInflationObservationDates",
                 "InflationCalendar", "InflationConvention"}
    if (any(child.tag not in supported for child in conv) or _text(conv, "Index") != curve.index_name
            or (conv.findtext("AdjustInflationObservationDates") or "false").strip().casefold()
            not in {"false", "n", "0"}):
        raise UnsupportedInputError("inflation par helper requires simple maturity alignment")
    cal = _calendar(_text(conv, "InflationCalendar"))
    bdc = _convention(_text(conv, "InflationConvention"))
    if curve.kind == "YY" and (cal != _calendar(_text(conv, "FixCalendar"))
                                or bdc != _convention(_text(conv, "FixConvention"))):
        raise UnsupportedInputError("YY aligned fixed and inflation calendars must agree")
    # The final fixing occurs before maturity for these positive-lag
    # instruments; latest-relevant date is their adjusted last payment.
    asof = ql.Date.from_date(curve.asof)
    return tuple(cal.adjust(asof + ql.Period(t), bdc).to_date() for t in tenors)
