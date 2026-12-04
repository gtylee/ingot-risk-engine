"""Strict, unresolved definitions from ORE StressTesting XML."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.ore_definitions.sensitivity import (
    FAMILIES, RiskDefinitionError, _bool, _children, _enum, _list, _number,
    _one, _qualifier, _root, _value,
)


@dataclass(frozen=True)
class StressShift:
    family: str
    qualifier: str
    qualifier_attribute: str
    shift_type: str
    values: tuple[float, ...]
    tenors: tuple[str, ...]
    expiries: tuple[str, ...]
    terms: tuple[str, ...]
    strikes: tuple[float, ...]
    bucket_values: tuple[tuple[tuple[tuple[str, str], ...], tuple[float, ...]], ...]
    source_xml: str


@dataclass(frozen=True)
class StressCase:
    name: str
    shifts: tuple[StressShift, ...]
    par_ir_curves: bool
    par_cap_floor_volatilities: bool
    par_survival_probability: bool
    source_xml: str


@dataclass(frozen=True)
class StressDefinitions:
    cases: tuple[StressCase, ...]
    use_spreaded_term_structures: bool
    source_xml: str


def _shift_values(node: ET.Element) -> tuple[tuple[float, ...], tuple]:
    size = _value(node, "ShiftSize", required=False)
    shifts = _one(node, "Shifts", required=False)
    if (size is None) == (shifts is None):
        raise RiskDefinitionError(f"expected exactly one ShiftSize or Shifts in {node.tag}")
    if size is not None:
        return (_number(size),), ()
    assert shifts is not None
    if shifts.attrib:
        raise RiskDefinitionError("Shifts attributes are unsupported")
    if not list(shifts):
        raw = (shifts.text or "").strip()
        if not raw:
            raise RiskDefinitionError("empty Shifts")
        values = tuple(_number(part.strip()) for part in raw.split(","))
        return values, ()
    _children(shifts, {"Shift"})
    if (shifts.text or "").strip():
        raise RiskDefinitionError("mixed Shifts text and Shift elements")
    buckets = []
    seen = set()
    for child in shifts:
        attrs = tuple(sorted(child.attrib.items()))
        if attrs in seen or list(child):
            raise RiskDefinitionError("duplicate or nested Shift bucket")
        seen.add(attrs)
        raw = (child.text or "").strip()
        if not raw:
            raise RiskDefinitionError("empty Shift")
        values = tuple(_number(part.strip()) for part in raw.split(","))
        buckets.append((attrs, values))
    return (), tuple(buckets)


def _stress_shift(section: str, node: ET.Element) -> StressShift:
    _, attribute, axes = FAMILIES[section]
    qualifier = _qualifier(node, attribute)
    axis_names = set(filter(None, axes.split(",")))
    allowed = {"ShiftType", "ShiftSize", "Shifts"} | axis_names
    _children(node, allowed)
    shift_type = _enum(_value(node, "ShiftType"), {"Absolute", "Relative"})
    values, buckets = _shift_values(node)
    if not axis_names and _one(node, "ShiftSize", required=False) is None:
        raise RiskDefinitionError(f"spot shift requires ShiftSize in {node.tag}")
    if axis_names and _one(node, "Shifts", required=False) is None:
        raise RiskDefinitionError(f"bucket shift requires Shifts in {node.tag}")
    tenors = _list(node, "ShiftTenors", periods=True, required="ShiftTenors" in axis_names)
    expiries = _list(node, "ShiftExpiries", periods=True, required="ShiftExpiries" in axis_names)
    terms = _list(node, "ShiftTerms", periods=True, required="ShiftTerms" in axis_names)
    strikes = _list(node, "ShiftStrikes", numbers=True)
    if "ShiftTenors" in axis_names and not tenors or "ShiftExpiries" in axis_names and not expiries or "ShiftTerms" in axis_names and not terms:
        raise RiskDefinitionError(f"missing buckets in {node.tag}")
    if not axis_names:
        if buckets or len(values) != 1:
            raise RiskDefinitionError(f"spot shift requires one ShiftSize in {node.tag}")
    elif section in {"DiscountCurves", "IndexCurves", "YieldCurves"}:
        if buckets or len(values) != len(tenors):
            raise RiskDefinitionError(f"curve Shifts must match ShiftTenors in {node.tag}")
    elif section in {"FxVolatilities", "EquityVolatilities"}:
        if buckets or len(values) != len(expiries):
            raise RiskDefinitionError(f"volatility Shifts must match ShiftExpiries in {node.tag}")
    elif section == "SwaptionVolatilities":
        if values or not buckets:
            raise RiskDefinitionError("swaption Shifts require Shift elements")
        for attrs, vals in buckets:
            keys = dict(attrs)
            if set(keys) not in (set(), {"expiry", "term"}) or len(vals) != 1:
                raise RiskDefinitionError("swaption Shift requires expiry and term, or neither")
            if keys and (keys["expiry"] not in expiries or keys["term"] not in terms):
                raise RiskDefinitionError("swaption Shift outside declared buckets")
    elif section == "CapFloorVolatilities":
        if values or len(buckets) != len(expiries):
            raise RiskDefinitionError("cap/floor Shifts must match ShiftExpiries")
        for attrs, vals in buckets:
            keys = dict(attrs)
            if set(keys) != {"tenor"} or keys["tenor"] not in expiries:
                raise RiskDefinitionError("cap/floor Shift tenor outside declared expiries")
            if len(vals) != (len(strikes) or 1):
                raise RiskDefinitionError("cap/floor Shift values must match strikes")
    return StressShift(section, qualifier, attribute, shift_type, values, tenors, expiries,
                       terms, strikes, buckets, ET.tostring(node, encoding="unicode"))


def parse_stress_xml(xml: str | bytes | Path) -> StressDefinitions:
    root = _root(xml, "StressTesting")
    if root.attrib:
        raise RiskDefinitionError("StressTesting attributes are unsupported")
    _children(root, {"UseSpreadedTermStructures", "StressTest"})
    spread = _value(root, "UseSpreadedTermStructures", required=False)
    cases = []
    names = set()
    for node in root.findall("StressTest"):
        if set(node.attrib) != {"id"} or not node.get("id", "").strip():
            raise RiskDefinitionError("StressTest requires one nonempty id")
        name = node.attrib["id"].strip()
        if name in names:
            raise RiskDefinitionError(f"duplicate StressTest id {name!r}")
        names.add(name)
        _children(node, set(FAMILIES) | {"ParShifts"})
        par = _one(node, "ParShifts", required=False)
        flags = (False, False, False)
        if par is not None:
            _children(par, {"IRCurves", "CapFloorVolatilities", "SurvivalProbability"})
            flags = tuple(_bool(_value(par, tag, required=False) or "false") for tag in
                          ("IRCurves", "CapFloorVolatilities", "SurvivalProbability"))
        shifts = []
        seen = set()
        for section in node:
            if section.tag not in FAMILIES:
                continue
            entry = FAMILIES[section.tag][0]
            _children(section, {entry})
            for child in section:
                shift = _stress_shift(section.tag, child)
                identity = (shift.family, shift.qualifier)
                if identity in seen:
                    raise RiskDefinitionError(f"duplicate stress factor {identity}")
                seen.add(identity)
                shifts.append(shift)
        if not shifts:
            raise RiskDefinitionError(f"StressTest {name!r} has no shifts")
        cases.append(StressCase(name, tuple(shifts), *flags, ET.tostring(node, encoding="unicode")))
    if not cases:
        raise RiskDefinitionError("StressTesting requires at least one StressTest")
    return StressDefinitions(tuple(cases), _bool(spread) if spread is not None else False,
                             ET.tostring(root, encoding="unicode"))
