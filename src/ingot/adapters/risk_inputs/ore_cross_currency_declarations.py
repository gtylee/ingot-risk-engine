"""Source declarations and quote-axis validation for cross-currency curve recipes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.conventions.indices import resolve_index
from ingot.market.ql_conventions import _period
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredCrossCurrencySegment:
    kind: str
    convention_id: str
    quote_ids: tuple[str, ...]
    discount_curve_id: str
    spot_rate_id: str
    projection_domestic_id: str = ""
    projection_foreign_id: str = ""


def _unique_text(node: ET.Element, child: str, label: str, *, required: bool = True) -> str:
    values = [(item.text or "").strip() for item in node.findall(f"./{child}")]
    if len(values) > 1 or (required and (not values or not values[0])):
        raise UnsupportedSensitivityError(f"selected {label} has missing or duplicate {child}")
    return values[0] if values else ""


def _source_segments(curve: ET.Element) -> tuple[ConfiguredCrossCurrencySegment, ...]:
    rows = []
    for node in curve.findall("./Segments/CrossCurrency"):
        kind = _unique_text(node, "Type", "cross-currency curve")
        quotes = tuple((quote.text or "").strip() for quote in node.findall("./Quotes/Quote"))
        if not quotes or any(not item for item in quotes) or len(set(quotes)) != len(quotes):
            raise UnsupportedSensitivityError("cross-currency segment quotes must be unique and explicit")
        rows.append(ConfiguredCrossCurrencySegment(
            kind, _unique_text(node, "Conventions", "cross-currency segment"), quotes,
            _unique_text(node, "DiscountCurve", "cross-currency segment"),
            _unique_text(node, "SpotRate", "cross-currency segment"),
            _unique_text(node, "ProjectionCurveDomestic", "basis segment", required=False),
            _unique_text(node, "ProjectionCurveForeign", "basis segment", required=False),
        ))
    return tuple(rows)


def _configured_convention(path: Path, identifier: str, tag: str) -> dict[str, str]:
    root = ET.parse(path).getroot()
    matches = [node for node in root.iter(tag)
               if _unique_text(node, "Id", f"{tag} convention") == identifier]
    if len(matches) != 1:
        raise UnsupportedSensitivityError(
            f"selected {tag} convention {identifier!r} is missing or ambiguous")
    return {child.tag: (child.text or "").strip() for child in matches[0]
            if child.tag != "Id"}


def validate_resettable_cross_currency_declarations(
    *, asof: ql.Date, fx_segment: ConfiguredCrossCurrencySegment,
    basis_segment: ConfiguredCrossCurrencySegment, fx_fields: Mapping[str, str],
    basis_fields: Mapping[str, str],
) -> None:
    """Validate selected resettable convention and quote axes before quote loading."""
    allowed_fx = {"Id", "SpotDays", "SourceCurrency", "TargetCurrency", "PointsFactor",
                  "AdvanceCalendar", "SpotRelative", "Convention"}
    allowed_basis = {"Id", "SettlementDays", "SettlementCalendar", "RollConvention",
                     "FlatIndex", "SpreadIndex", "IsResettable", "FlatIndexIsResettable",
                     "FlatTenor", "SpreadTenor"}
    unsupported = (set(fx_fields) - allowed_fx) | (set(basis_fields) - allowed_basis)
    if unsupported:
        raise UnsupportedSensitivityError(
            "selected cross-currency conventions declare unsupported fields: "
            + ", ".join(sorted(unsupported)))
    source, target = _currency_pair(fx_segment.spot_rate_id)
    if ((fx_fields.get("SourceCurrency", "").upper(),
         fx_fields.get("TargetCurrency", "").upper()) != (source, target)
            or basis_segment.spot_rate_id != fx_segment.spot_rate_id):
        raise UnsupportedSensitivityError("FX-forward convention orientation differs from its spot quote")

    def ascending(ids: tuple[str, ...], prefix: tuple[str, ...], tenor_at: int, label: str):
        maturities = []
        for quote_id in ids:
            parts = quote_id.split("/")
            if len(parts) != len(prefix) + 1 or tuple(parts[:len(prefix)]) != prefix:
                raise UnsupportedSensitivityError(
                    f"selected {label} quote {quote_id!r} has unsupported pair orientation"
                )
            try:
                tenor = parts[tenor_at].upper()
                if label == "FX-forward" and tenor in {"ON", "TN", "SN"}:
                    maturity = asof + ql.Period(
                        {"ON": 1, "TN": 2, "SN": 3}[tenor], ql.Days)
                else:
                    maturity = asof + _period(tenor)
            except Exception as exc:
                raise UnsupportedSensitivityError(
                    f"selected {label} quote {quote_id!r} has invalid tenor"
                ) from exc
            if maturity <= asof or (maturities and maturity <= maturities[-1]):
                raise UnsupportedSensitivityError(f"selected {label} tenors must be unique and ascending")
            maturities.append(maturity)

    ascending(fx_segment.quote_ids, ("FXFWD", "RATE", source, target), 4, "FX-forward")
    try:
        flat_index = resolve_index(basis_fields["FlatIndex"])
        spread_index = resolve_index(basis_fields["SpreadIndex"])
    except (KeyError, ValueError) as exc:
        raise UnsupportedSensitivityError("resettable basis index convention is unsupported") from exc
    if not _source_flag(basis_fields.get("FlatIndexIsResettable", ""),
                        "FlatIndexIsResettable"):
        raise UnsupportedSensitivityError(
            "resettable cross-currency basis requires a resettable flat index")
    if (flat_index.currency != target or spread_index.currency != source
            or not _source_flag(basis_fields.get("IsResettable", ""), "IsResettable")):
        raise UnsupportedSensitivityError("resettable basis orientation differs from the FX quote")
    maturities = []
    for quote_id in basis_segment.quote_ids:
        parts = quote_id.split("/")
        if (len(parts) != 7 or parts[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]
                or parts[2].upper() != flat_index.currency
                or parts[4].upper() != spread_index.currency):
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} has unsupported currency orientation"
            )
        try:
            flat_tenor, spread_tenor, maturity_tenor = map(_period, (parts[3], parts[5], parts[6]))
        except Exception as exc:
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} has invalid tenor"
            ) from exc
        flat_index_tenor = flat_index.tenor or "1D"
        spread_index_tenor = spread_index.tenor or "1D"
        if flat_tenor != _period(flat_index_tenor) or spread_tenor != _period(spread_index_tenor):
            raise UnsupportedSensitivityError(
                f"selected cross-currency basis quote {quote_id!r} tenor differs from its index convention"
            )
        for field, convention, default in (
            ("FlatTenor", flat_index, flat_index.tenor or "3M"),
            ("SpreadTenor", spread_index, spread_index.tenor or "3M"),
        ):
            try:
                configured = _period(basis_fields.get(field, default))
            except Exception as exc:
                raise UnsupportedSensitivityError(
                    f"selected cross-currency basis {field} is invalid"
                ) from exc
            if convention.overnight and configured.length() <= 0:
                raise UnsupportedSensitivityError(
                    f"selected cross-currency basis {field} must be positive"
                )
        maturity = asof + maturity_tenor
        if maturity <= asof or (maturities and maturity <= maturities[-1]):
            raise UnsupportedSensitivityError("selected cross-currency basis tenors must be unique and ascending")
        maturities.append(maturity)


def _source_flag(value: str, label: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"y", "yes", "true", "1"}:
        return True
    if normalized in {"n", "no", "false", "0", ""}:
        return False
    raise UnsupportedSensitivityError(f"selected {label} flag {value!r} is invalid")


def _currency_pair(quote_id: str) -> tuple[str, str]:
    parts = quote_id.split("/")
    if (len(parts) != 4 or parts[:2] != ["FX", "RATE"] or len(parts[2]) != 3
            or len(parts[3]) != 3 or parts[2].upper() == parts[3].upper()):
        raise UnsupportedSensitivityError(f"selected FX source {quote_id!r} has invalid orientation")
    return parts[2].upper(), parts[3].upper()
