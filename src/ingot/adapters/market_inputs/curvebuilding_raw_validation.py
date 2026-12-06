"""Pinned raw-input validation for CurveBuilding source recipes."""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawError,
    _CONVENTION_FIELDS,
    _CURVE_RECIPES,
    _series,
)

def _source_bytes(path: Path, label: str, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CurveBuildingRawError(f"{label} must be a regular raw source file")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise CurveBuildingRawError(f"{label} differs from pinned ORE curve source")
    return raw

def _parse_curve_config(raw: bytes) -> dict[str, ET.Element]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw YieldCurve configuration") from exc
    if root.tag != "CurveConfiguration":
        raise CurveBuildingRawError("CurveConfiguration root is required")
    curves: dict[str, ET.Element] = {}
    for node in root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("CurveId") or "").strip()
        if not curve_id or curve_id in curves:
            raise CurveBuildingRawError("raw YieldCurve IDs are empty or duplicated")
        curves[curve_id] = node
    return curves

def _validate_curve_recipe(curves: Mapping[str, ET.Element], curve_id: str) -> None:
    node = curves.get(curve_id)
    if node is None:
        raise CurveBuildingRawError(f"raw {curve_id} curve definition is missing")
    currency = curve_id[:3]
    dependency = curve_id if curve_id.endswith("1D") else currency + "1D"
    if (node.findtext("Currency") or "").strip() != currency or (node.findtext("DiscountCurve") or "").strip() != dependency:
        raise CurveBuildingRawError(f"raw {curve_id} currency or discount dependency changed")
    segments = node.findall("./Segments/*")
    expected = _CURVE_RECIPES[curve_id]
    actual = tuple(
        (
            segment.findtext("Type") or "",
            segment.findtext("Conventions") or "",
            tuple((quote.text or "").strip() for quote in segment.findall("./Quotes/Quote")),
        )
        for segment in segments
    )
    expected_tags = tuple("TenorBasis" if convention == "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS" else "Simple" for _, convention, _ in expected)
    if len(segments) != len(expected) or tuple(segment.tag for segment in segments) != expected_tags or actual != expected:
        raise CurveBuildingRawError(f"raw {curve_id} quote recipe differs from the supported source")
    if curve_id == "GBP3M" and any(convention == "GBP-LIBOR-3M-6M-BASIS-CONVENTIONS" for _, convention, _ in expected):
        basis = node.findall("./Segments/TenorBasis")
        if len(basis) != 1 or (basis[0].findtext("ProjectionCurvePay") or "").strip() != "GBP6M" or (basis[0].findtext("ProjectionCurveReceive") or "").strip():
            raise CurveBuildingRawError("raw GBP3M tenor-basis projection mapping changed")
    overrides = tuple(
        (name, (node.findtext(name) or "").strip())
        for name in ("InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance")
        if node.find(name) is not None
    )
    supported_overrides = {
        "CHF1D": (("InterpolationVariable", "Discount"), ("InterpolationMethod", "LogLinear"), ("YieldCurveDayCounter", "A365"), ("Tolerance", "0.000000000001")),
        "JPY1D": (("InterpolationVariable", "Discount"), ("InterpolationMethod", "LogLinear"), ("YieldCurveDayCounter", "A365"), ("Tolerance", "0.000000000001")),
    }
    if overrides != supported_overrides.get(curve_id, ()):
        raise CurveBuildingRawError(f"raw {curve_id} interpolation override changed")

def _validate_conventions(raw: bytes) -> None:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw conventions XML") from exc
    if root.tag != "Conventions":
        raise CurveBuildingRawError("Conventions root is required")
    for convention_id, (tag, expected) in _CONVENTION_FIELDS.items():
        matches = [node for node in root.iter() if (node.findtext("Id") or "").strip() == convention_id]
        if len(matches) != 1 or matches[0].tag != tag:
            raise CurveBuildingRawError(f"raw {convention_id} convention is missing or duplicated")
        actual = {
            child.tag: (child.text or "").strip()
            for child in matches[0]
            if child.tag != "Id"
        }
        if actual != dict(expected):
            raise CurveBuildingRawError(f"raw {convention_id} convention changed")

def _validate_discount_ratio(curves: Mapping[str, ET.Element]) -> None:
    expected = {
        "EUR-IN-USD": (
            "EUR",
            (
                ("FX Forward", "EUR-USD-FX-CONVENTIONS", ("FXFWD/RATE/EUR/USD/3M", "FXFWD/RATE/EUR/USD/6M", "FXFWD/RATE/EUR/USD/9M", "FXFWD/RATE/EUR/USD/12M"), "USD1D", "FX/RATE/EUR/USD", "", ""),
                ("Cross Currency Basis Swap", "EUR-USD-XCCY-BASIS-CONVENTIONS", _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/", ("2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")), "USD1D", "FX/RATE/EUR/USD", "EUR3M", "USD3M"),
            ),
        ),
        "GBP-IN-USD": (
            "GBP",
            (("Cross Currency Basis Swap", "USD-GBP-XCCY-BASIS-CONVENTIONS", _series("CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/GBP/3M/", ("1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "40Y", "50Y")), "USD1D", "FX/RATE/GBP/USD", "GBP3M", "USD3M"),),
        ),
    }
    for curve_id, (currency, expected_segments) in expected.items():
        node = curves.get(curve_id)
        if node is None or (node.findtext("Currency") or "").strip() != currency or (node.findtext("DiscountCurve") or "").strip():
            raise CurveBuildingRawError(f"raw {curve_id} cross-currency definition changed")
        actual_segments = []
        for segment in node.findall("./Segments/CrossCurrency"):
            actual_segments.append((
                (segment.findtext("Type") or "").strip(),
                (segment.findtext("Conventions") or "").strip(),
                tuple((quote.text or "").strip() for quote in segment.findall("./Quotes/Quote")),
                (segment.findtext("DiscountCurve") or "").strip(),
                (segment.findtext("SpotRate") or "").strip(),
                (segment.findtext("ProjectionCurveDomestic") or "").strip(),
                (segment.findtext("ProjectionCurveForeign") or "").strip(),
            ))
        if tuple(actual_segments) != expected_segments:
            raise CurveBuildingRawError(f"raw {curve_id} cross-currency quote recipe changed")
        if tuple((node.findtext(name) or "").strip() for name in ("InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance")) != ("Discount", "LogLinear", "A365", "0.000000000001"):
            raise CurveBuildingRawError(f"raw {curve_id} discount interpolation changed")
    ratio = curves.get("GBP-IN-EUR")
    expected_ratio = (
        ("EUR", "EUR1D"),
        ("GBP", "GBP-IN-USD"),
        ("EUR", "EUR-IN-USD"),
    )
    if ratio is None or (ratio.findtext("Currency") or "").strip() != "GBP":
        raise CurveBuildingRawError("raw GBP-IN-EUR discount-ratio definition changed")
    ratio_node = ratio.find("./Segments/DiscountRatio")
    actual_ratio = tuple(
        (child.get("currency", ""), (child.text or "").strip())
        for child in (ratio_node.find("BaseCurve"), ratio_node.find("NumeratorCurve"), ratio_node.find("DenominatorCurve"))
    ) if ratio_node is not None and ratio_node.find("BaseCurve") is not None and ratio_node.find("NumeratorCurve") is not None and ratio_node.find("DenominatorCurve") is not None else ()
    if actual_ratio != expected_ratio or len(ratio.findall("./Segments/*")) != 1:
        raise CurveBuildingRawError("raw GBP-IN-EUR ratio inputs differ from the supported source")

def _quotes(raw: bytes, required: set[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    try:
        lines = raw.decode("utf-8").splitlines()
        for line in lines:
            fields = line.split()
            if len(fields) != 3 or fields[1] not in required:
                continue
            if fields[0] != "20160205" or fields[1] in result:
                raise CurveBuildingRawError(f"duplicate or incorrectly dated raw quote {fields[1]}")
            value = float(fields[2])
            if not math.isfinite(value):
                raise CurveBuildingRawError(f"invalid raw quote {fields[1]}")
            result[fields[1]] = value
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, CurveBuildingRawError):
            raise
        raise CurveBuildingRawError("raw market data is invalid") from exc
    if result.keys() != required:
        missing = sorted(required - result.keys())
        raise CurveBuildingRawError(f"raw market quote set is incomplete: {missing[0] if missing else 'duplicate'}")
    return result

def _required_domestic_quotes(curve_ids: tuple[str, ...]) -> set[str]:
    return {
        key
        for curve_id in curve_ids
        for _, _, keys in _CURVE_RECIPES[curve_id]
        for key in keys
    }
