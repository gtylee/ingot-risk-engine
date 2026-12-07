"""Typed configuration roles for raw CurveBuilding cross-currency segments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import CurveBuildingRawError


@dataclass(frozen=True, slots=True)
class CrossCurrencySegment:
    curve_id: str
    curve_currency: str
    segment_type: str
    quote_keys: tuple[str, ...]
    convention_id: str
    discount_curve_id: str
    spot_rate_id: str
    projection_domestic_id: str = ""
    projection_foreign_id: str = ""


def cross_currency_segments(raw: bytes) -> tuple[CrossCurrencySegment, ...]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw curve configuration XML") from exc
    result = []
    curve_ids: set[str] = set()
    for curve in root.iter("YieldCurve"):
        curve_id = (curve.findtext("CurveId") or "").strip()
        currency = (curve.findtext("Currency") or "").strip().upper()
        if not curve_id or not currency:
            continue
        if curve_id in curve_ids:
            raise CurveBuildingRawError(f"raw curve configuration duplicates {curve_id}")
        curve_ids.add(curve_id)
        for segment in curve.findall("./Segments/CrossCurrency"):
            segment_type = (segment.findtext("Type") or "").strip()
            quote_keys = tuple((node.text or "").strip()
                               for node in segment.findall("./Quotes/Quote"))
            convention = (segment.findtext("Conventions") or "").strip()
            discount = (segment.findtext("DiscountCurve") or "").strip()
            spot = (segment.findtext("SpotRate") or "").strip()
            projection_domestic = (segment.findtext("ProjectionCurveDomestic") or "").strip()
            projection_foreign = (segment.findtext("ProjectionCurveForeign") or "").strip()
            if (segment_type not in {"FX Forward", "Cross Currency Basis Swap"}
                    or not quote_keys or any(not key for key in quote_keys)
                    or not convention or not discount or not spot):
                raise CurveBuildingRawError("raw cross-currency segment roles are incomplete")
            if segment_type == "Cross Currency Basis Swap" and (
                    not projection_domestic or not projection_foreign):
                raise CurveBuildingRawError("raw cross-currency projection roles are incomplete")
            result.append(CrossCurrencySegment(
                curve_id, currency, segment_type, quote_keys, convention,
                discount, spot, projection_domestic, projection_foreign,
            ))
    if not result:
        raise CurveBuildingRawError("raw curve configuration has no cross-currency segments")
    return tuple(result)


def curve_currencies(*raw_sources: bytes) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in raw_sources:
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise CurveBuildingRawError("invalid raw curve configuration XML") from exc
        for curve in root.iter("YieldCurve"):
            curve_id = (curve.findtext("CurveId") or "").strip()
            currency = (curve.findtext("Currency") or "").strip().upper()
            if not curve_id or not currency:
                continue
            previous = result.setdefault(curve_id, currency)
            if previous != currency:
                raise CurveBuildingRawError(f"raw curve {curve_id} has conflicting currencies")
    return result


def convention_fields(raw: bytes, convention_id: str) -> dict[str, str]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw conventions XML") from exc
    matches = [node for node in root.iter()
               if (node.findtext("Id") or "").strip() == convention_id]
    if len(matches) != 1 or matches[0].tag not in {"FX", "CrossCurrencyBasis"}:
        raise CurveBuildingRawError(f"raw convention {convention_id} is missing or duplicated")
    return {child.tag: (child.text or "").strip()
            for child in matches[0] if child.tag != "Id"}


def index_currency(index_id: str) -> str:
    parts = index_id.upper().split("-")
    if (len(parts) != 3 or parts[0] not in {"EUR", "GBP", "USD"}
            or parts[1] not in {"EURIBOR", "LIBOR"} or not parts[2]):
        raise CurveBuildingRawError(f"unsupported raw cross-currency index {index_id!r}")
    if (parts[0] == "EUR") != (parts[1] == "EURIBOR"):
        raise CurveBuildingRawError(f"raw cross-currency index family disagrees with {index_id!r}")
    return parts[0]


def index_projection(segment: CrossCurrencySegment, index_id: str,
                     curve_ccys: Mapping[str, str]) -> str:
    currency = index_currency(index_id)
    projection_id = (segment.projection_domestic_id
                     if currency == segment.curve_currency
                     else segment.projection_foreign_id)
    if curve_ccys.get(projection_id) != currency:
        raise CurveBuildingRawError(f"raw basis projection role for {index_id} is inconsistent")
    return projection_id


def fx_convention_for_pair(raw: bytes, source: str, target: str) -> dict[str, str]:
    source, target = source.upper(), target.upper()
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise CurveBuildingRawError("invalid raw conventions XML") from exc
    direct = []
    inverse = []
    for node in root.iter("FX"):
        convention_id = (node.findtext("Id") or "").strip()
        if not convention_id.endswith("-FX-CONVENTIONS"):
            continue
        currencies = {
            (node.findtext("SourceCurrency") or "").strip().upper(),
            (node.findtext("TargetCurrency") or "").strip().upper(),
        }
        if currencies == {source, target}:
            fields = {child.tag: (child.text or "").strip()
                      for child in node if child.tag != "Id"}
            pair = (fields.get("SourceCurrency", "").upper(),
                    fields.get("TargetCurrency", "").upper())
            (direct if pair == (source, target) else inverse).append(fields)
    matches = direct if direct else inverse
    if len(matches) != 1:
        raise CurveBuildingRawError(
            f"raw FX settlement convention for {source}/{target} is missing or ambiguous"
        )
    return matches[0]
