"""Strict, unresolved definitions from ORE SensitivityAnalysis XML."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET


class RiskDefinitionError(ValueError):
    """An XML definition is malformed or outside the supported parsing subset."""


@dataclass(frozen=True)
class SourceShift:
    family: str
    qualifier: str
    qualifier_attribute: str
    shift_type: str
    shift_size: float
    shift_scheme: str
    keyed_shift_types: tuple[tuple[str, str], ...]
    keyed_shift_sizes: tuple[tuple[str, float], ...]
    keyed_shift_schemes: tuple[tuple[str, str], ...]
    tenors: tuple[str, ...]
    expiries: tuple[str, ...]
    terms: tuple[str, ...]
    strikes: tuple[float, ...]
    index: str | None
    currency: str | None
    is_relative: bool | None
    par_conversion_xml: str | None
    source_xml: str


@dataclass(frozen=True)
class SensitivityDefinitions:
    shifts: tuple[SourceShift, ...]
    compute_gamma: bool
    cross_gamma_filter: tuple[tuple[str, str], ...]
    use_spreaded_term_structures: bool
    par_conversion_excludes: tuple[str, ...]
    par_sensi_remove_fixing: str | None
    par_conversion_matrix_regularisation: str
    source_xml: str


# These are ORE section, entry, qualifier attribute, and bucket axes. The
# qualifier remains an unresolved source string until the registry owner maps it.
FAMILIES = {
    "DiscountCurves": ("DiscountCurve", "ccy", "ShiftTenors"),
    "IndexCurves": ("IndexCurve", "index", "ShiftTenors"),
    "YieldCurves": ("YieldCurve", "name", "ShiftTenors"),
    "FxSpots": ("FxSpot", "ccypair", ""),
    "FxVolatilities": ("FxVolatility", "ccypair", "ShiftExpiries,ShiftStrikes"),
    "EquitySpots": ("EquitySpot", "equity", ""),
    "EquityVolatilities": ("EquityVolatility", "equity", "ShiftExpiries,ShiftStrikes"),
    "SwaptionVolatilities": ("SwaptionVolatility", "key", "ShiftExpiries,ShiftTerms,ShiftStrikes"),
    "CapFloorVolatilities": ("CapFloorVolatility", "key", "ShiftExpiries,ShiftStrikes"),
}
SENSITIVITY_FAMILIES = {
    **FAMILIES,
    "CreditCurves": ("CreditCurve", "name", "ShiftTenors"),
}
_PERIOD = re.compile(r"[0-9]+[DWMY]\Z", re.I)


def _root(xml: str | bytes | Path, expected: str) -> ET.Element:
    try:
        if isinstance(xml, Path):
            root = ET.parse(xml).getroot()
        else:
            root = ET.fromstring(xml)
    except (ET.ParseError, OSError) as exc:
        raise RiskDefinitionError(f"invalid XML: {exc}") from exc
    if root.tag != expected:
        raise RiskDefinitionError(f"expected {expected} root, got {root.tag}")
    return root


def _children(node: ET.Element, allowed: set[str]) -> None:
    unknown = {child.tag for child in node} - allowed
    if unknown:
        raise RiskDefinitionError(f"unsupported {node.tag} children: {sorted(unknown)}")


def _one(node: ET.Element, tag: str, *, required: bool = True) -> ET.Element | None:
    children = node.findall(tag)
    if len(children) > 1 or required and not children:
        raise RiskDefinitionError(f"expected {'one' if required else 'at most one'} {tag} in {node.tag}")
    return children[0] if children else None


def _value(node: ET.Element, tag: str, *, required: bool = True) -> str | None:
    child = _one(node, tag, required=required)
    if child is None:
        return None
    if child.attrib or list(child):
        raise RiskDefinitionError(f"{tag} must be plain text")
    value = (child.text or "").strip()
    if required and not value:
        raise RiskDefinitionError(f"empty {tag}")
    return value


def _number(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise RiskDefinitionError(f"invalid number {value!r}") from exc
    if not isfinite(result):
        raise RiskDefinitionError(f"non-finite number {value!r}")
    return result


def _bool(value: str) -> bool:
    if value.lower() in {"true", "1"}:
        return True
    if value.lower() in {"false", "0"}:
        return False
    raise RiskDefinitionError(f"invalid boolean {value!r}")


def _enum(value: str, choices: set[str]) -> str:
    if value not in choices:
        raise RiskDefinitionError(f"unsupported value {value!r}; expected {sorted(choices)}")
    return value


def _list(node: ET.Element, tag: str, *, periods: bool = False, numbers: bool = False,
          required: bool = False) -> tuple:
    raw = _value(node, tag, required=required)
    if raw is None or not raw:
        return ()
    values = tuple(item.strip() for item in raw.split(","))
    if any(not item for item in values):
        raise RiskDefinitionError(f"empty bucket in {tag}")
    if periods and any(not _PERIOD.fullmatch(item) or int(item[:-1]) == 0 for item in values):
        raise RiskDefinitionError(f"invalid period in {tag}: {raw!r}")
    return tuple(_number(item) for item in values) if numbers else values


def _keyed(node: ET.Element, tag: str, *, kind: str) -> tuple[object, tuple]:
    base = None
    keyed = []
    seen = set()
    for child in node.findall(tag):
        if set(child.attrib) - {"key"} or list(child):
            raise RiskDefinitionError(f"unsupported {tag} attributes or children")
        key = child.get("key", "")
        if key in seen:
            raise RiskDefinitionError(f"duplicate {tag} key {key!r}")
        seen.add(key)
        raw = (child.text or "").strip()
        if not raw:
            raise RiskDefinitionError(f"empty {tag}")
        value = _number(raw) if kind == "number" else _enum(raw, {"Absolute", "Relative"} if kind == "type" else {"Forward", "Backward", "Central"})
        if key:
            keyed.append((key, value))
        else:
            base = value
    if base is None and kind != "scheme":
        raise RiskDefinitionError(f"missing unkeyed {tag}")
    return (base if base is not None else "Forward"), tuple(keyed)


def _qualifier(node: ET.Element, attribute: str) -> str:
    aliases = {"ccy"} if node.tag in {"SwaptionVolatility", "CapFloorVolatility"} else set()
    if set(node.attrib) - {attribute} - aliases:
        raise RiskDefinitionError(f"unsupported {node.tag} attributes")
    values = [node.get(name) for name in (attribute, *aliases) if node.get(name)]
    if len(values) != 1 or not values[0].strip():
        raise RiskDefinitionError(f"expected one {attribute} qualifier on {node.tag}")
    return values[0].strip()


def parse_sensitivity_xml(xml: str | bytes | Path) -> SensitivityDefinitions:
    root = _root(xml, "SensitivityAnalysis")
    if root.attrib:
        raise RiskDefinitionError("SensitivityAnalysis attributes are unsupported")
    controls = {"ComputeGamma", "CrossGammaFilter", "UseSpreadedTermStructures",
                "ParConversionExcludes", "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"}
    _children(root, controls | set(SENSITIVITY_FAMILIES))
    shifts = []
    seen = set()
    for section in root:
        if section.tag not in SENSITIVITY_FAMILIES:
            continue
        entry, attribute, axes = SENSITIVITY_FAMILIES[section.tag]
        _children(section, {entry})
        for node in section:
            allowed = {"ShiftType", "ShiftSize", "ShiftScheme"} | set(filter(None, axes.split(",")))
            if "ShiftExpiries" in allowed:
                allowed.add("IsRelative")
            if node.tag == "YieldCurve":
                allowed.add("CurveType")
            if node.tag == "CapFloorVolatility":
                allowed.add("Index")
            if node.tag == "CreditCurve":
                allowed.add("Currency")
            if node.tag in {"DiscountCurve", "IndexCurve", "YieldCurve", "CapFloorVolatility", "CreditCurve"}:
                allowed.add("ParConversion")
            _children(node, allowed)
            qualifier = _qualifier(node, attribute)
            identity = (section.tag, qualifier)
            if identity in seen:
                raise RiskDefinitionError(f"duplicate sensitivity factor {identity}")
            seen.add(identity)
            shift_type, keyed_types = _keyed(node, "ShiftType", kind="type")
            size, keyed_sizes = _keyed(node, "ShiftSize", kind="number")
            scheme, keyed_schemes = _keyed(node, "ShiftScheme", kind="scheme")
            if "CurveType" in allowed:
                _value(node, "CurveType", required=False)
            index = _value(node, "Index", required=True) if "Index" in allowed else None
            tenors = _list(node, "ShiftTenors", periods=True, required="ShiftTenors" in allowed)
            expiries = _list(node, "ShiftExpiries", periods=True, required="ShiftExpiries" in allowed)
            terms = _list(node, "ShiftTerms", periods=True, required="ShiftTerms" in allowed)
            strikes = _list(node, "ShiftStrikes", numbers=True)
            currency = _value(node, "Currency", required=True) if "Currency" in allowed else None
            if currency is not None and (len(currency) != 3 or not currency.isascii() or not currency.isalpha()):
                raise RiskDefinitionError("CreditCurve Currency must be a three-letter code")
            relative_raw = _value(node, "IsRelative", required=False) if "IsRelative" in allowed else None
            par = _one(node, "ParConversion", required=False) if "ParConversion" in allowed else None
            if par is not None:
                _children(par, {"Instruments", "SingleCurve", "DiscountCurve", "OtherCurrency", "Conventions"})
                _list(par, "Instruments", required=True)
                _bool(_value(par, "SingleCurve"))
                _value(par, "DiscountCurve", required=False)
                _value(par, "OtherCurrency", required=False)
                conventions = _one(par, "Conventions", required=True)
                _children(conventions, {"Convention"})
                for convention in conventions:
                    if set(convention.attrib) != {"id"} or not convention.get("id") or not (convention.text or "").strip() or list(convention):
                        raise RiskDefinitionError("invalid ParConversion Convention")
            if "ShiftTenors" in allowed and not tenors or "ShiftExpiries" in allowed and not expiries or "ShiftTerms" in allowed and not terms:
                raise RiskDefinitionError(f"missing buckets in {node.tag}")
            shifts.append(SourceShift(section.tag, qualifier, attribute, shift_type, size, scheme,
                                      keyed_types, keyed_sizes, keyed_schemes, tenors, expiries,
                                      terms, strikes, index, currency,
                                      _bool(relative_raw) if relative_raw is not None else None,
                                      ET.tostring(par, encoding="unicode") if par is not None else None,
                                      ET.tostring(node, encoding="unicode")))
    gamma_raw = _value(root, "ComputeGamma", required=False)
    spread_raw = _value(root, "UseSpreadedTermStructures", required=False)
    filter_node = _one(root, "CrossGammaFilter", required=False)
    pairs = []
    if filter_node is not None:
        _children(filter_node, {"Pair"})
        for pair in filter_node:
            if pair.attrib or list(pair):
                raise RiskDefinitionError("CrossGammaFilter Pair must be text")
            tokens = tuple(part.strip() for part in (pair.text or "").split(","))
            if len(tokens) != 2 or not all(tokens):
                raise RiskDefinitionError("CrossGammaFilter Pair requires two names")
            pairs.append(tokens)
    excludes_node = _one(root, "ParConversionExcludes", required=False)
    excludes = ()
    if excludes_node is not None:
        _children(excludes_node, {"Type"})
        excludes = tuple((child.text or "").strip() for child in excludes_node)
        if any(not item or child.attrib or list(child) for item, child in zip(excludes, excludes_node)):
            raise RiskDefinitionError("invalid ParConversionExcludes Type")
    fixing = _value(root, "ParSensiRemoveFixing", required=False)
    regularisation = _value(root, "ParConversionMatrixRegularisation", required=False) or "Silent"
    _enum(regularisation, {"Silent", "Warning", "Disable"})
    return SensitivityDefinitions(tuple(shifts), _bool(gamma_raw) if gamma_raw is not None else True,
                                  tuple(pairs), _bool(spread_raw) if spread_raw is not None else False,
                                  excludes, fixing, regularisation,
                                  ET.tostring(root, encoding="unicode"))
