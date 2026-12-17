"""Source evidence for currency-bearing fields in selected CCS yield helpers."""
from __future__ import annotations

from pathlib import Path
from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_yield_types import (
    CcsYieldCurrencyField, SelectedHelperCurrencyUse, selected_helper_currency_fields,
)
from ingot.adapters.ore_index_inputs import resolve_configured_index


def tenor_basis_two_currency_fields(
    *, output_reference: str, curve_node, segment, convention, currency: str,
    curve_config_file: Path, conventions_file: Path, convention_id: str,
    quote_ids: tuple[str, ...], discount_id: str,
    long_projection_id: str, short_projection_id: str,
    long_dependency: str, short_dependency: str,
    long_index: str, short_index: str,
) -> tuple[CcsYieldCurrencyField, ...]:
    field_map = [
        ("curveConfigFile", "curve", "Currency", currency, output_reference),
        ("curveConfigFile", "curve", "DiscountCurve", discount_id,
         f"Yield/{currency}/{discount_id}"),
    ]
    if segment.findall("./ProjectionCurvePay"):
        field_map.append(("curveConfigFile", "segment", "ProjectionCurvePay",
                          long_projection_id, long_dependency))
    if segment.findall("./ProjectionCurveReceive"):
        field_map.append(("curveConfigFile", "segment", "ProjectionCurveReceive",
                          short_projection_id, short_dependency))
    field_map.extend((
        ("conventionsFile", "convention", "LongIndex", long_index, long_dependency),
        ("conventionsFile", "convention", "ShortIndex", short_index, short_dependency),
    ))
    return selected_helper_currency_fields(
        output_reference=output_reference, curve_node=curve_node, segment=segment,
        convention=convention, currency=currency, curve_config_file=curve_config_file,
        conventions_file=conventions_file, segment_type="Tenor Basis Two Swaps",
        convention_id=convention_id, quote_ids=quote_ids, field_map=tuple(field_map),
    )


def bma_basis_currency_fields(
    *, output_reference: str, curve_node, segment, convention, currency: str,
    curve_config_file: Path, conventions_file: Path, convention_id: str,
    quote_ids: tuple[str, ...], discount_id: str, projection_id: str,
    projection_reference: str, bma_index: str, index_name: str,
) -> tuple[CcsYieldCurrencyField, ...]:
    return selected_helper_currency_fields(
        output_reference=output_reference, curve_node=curve_node, segment=segment,
        convention=convention, currency=currency, curve_config_file=curve_config_file,
        conventions_file=conventions_file, segment_type="BMA Basis Swap",
        convention_id=convention_id, quote_ids=quote_ids,
        field_map=(
            ("curveConfigFile", "curve", "Currency", currency, output_reference),
            ("curveConfigFile", "curve", "DiscountCurve", discount_id,
             f"Yield/{currency}/{discount_id}"),
            ("curveConfigFile", "segment", "ProjectionCurve", projection_id,
             projection_reference),
            ("conventionsFile", "convention", "BMAIndex", bma_index, output_reference),
            ("conventionsFile", "convention", "Index", index_name, projection_reference),
        ),
    )


__all__ = ["bma_basis_currency_fields", "tenor_basis_two_currency_fields"]


def selected_cross_currency_uses(
    *, output_reference: str, curve_node: ET.Element, conventions_root: ET.Element,
    pillars, curve_config_file: Path, conventions_file: Path,
    available_references: frozenset[str],
) -> tuple[SelectedHelperCurrencyUse, ...]:
    """Bind only FX/XCCY fields belonging to segments that produced pillars."""
    config_raw = Path(curve_config_file).read_bytes()
    convention_raw = Path(conventions_file).read_bytes()
    config_hash, convention_hash = sha256(config_raw).hexdigest(), sha256(convention_raw).hexdigest()
    used_quotes = {item.quote_key for item in pillars}
    currency = (curve_node.findtext("./Currency") or "").strip().upper()
    curve_id = (curve_node.findtext("./CurveId") or "").strip()
    if not currency or not curve_id or output_reference != f"Yield/{currency}/{curve_id}":
        raise ValueError("selected cross-currency output reference differs from its source curve")
    curve_nodes = [node for node in ET.fromstring(config_raw).findall("./YieldCurves/YieldCurve")
                   if (node.findtext("./CurveId") or "").strip() == curve_id]
    if len(curve_nodes) != 1 or ET.tostring(curve_nodes[0]) != ET.tostring(curve_node):
        raise ValueError("selected cross-currency curve source is missing or ambiguous")
    uses: list[SelectedHelperCurrencyUse] = []
    def add(segment_type: str, convention_id: str, quote_ids: tuple[str, ...],
            source_file: str, field_name: str, token: str, source_path: str,
            source_hash: str, effective: str, token_kind: str = "currency") -> None:
        if quote_ids:
            uses.append(SelectedHelperCurrencyUse(
                output_reference, segment_type, convention_id, quote_ids,
                source_file, field_name, token, source_path, source_hash,
                token_kind, effective.upper()))

    for segment in curve_node.findall("./Segments/CrossCurrency"):
        segment_type = (segment.findtext("./Type") or "").strip()
        quote_ids = tuple((node.text or "").strip() for node in segment.findall("./Quotes/Quote")
                          if (node.text or "").strip() in used_quotes)
        if not quote_ids:
            continue
        convention_id = (segment.findtext("./Conventions") or "").strip()
        convention_tag = {
            "FX Forward": "FX",
            "Cross Currency Basis Swap": "CrossCurrencyBasis",
            "Cross Currency Fix Float Swap": "CrossCurrencyFixFloat",
        }.get(segment_type)
        if convention_tag is None:
            raise ValueError(f"unsupported selected cross-currency provenance type {segment_type!r}")
        convention_nodes = [node for node in conventions_root.findall(f"./{convention_tag}")
                            if (node.findtext("./Id") or "").strip() == convention_id]
        if len(convention_nodes) != 1:
            raise ValueError(f"selected convention {convention_id!r} is missing or ambiguous")
        convention = convention_nodes[0]
        add(segment_type, convention_id, quote_ids, "curveConfigFile", "Currency",
            currency, f"YieldCurves/YieldCurve[CurveId='{curve_id}']/Currency",
            config_hash, currency)
        floating_currency = None
        for field_name in {
            "FX": ("SourceCurrency", "TargetCurrency"),
            "CrossCurrencyBasis": ("FlatIndex", "SpreadIndex"),
            "CrossCurrencyFixFloat": ("FixedCurrency", "Index"),
        }[convention_tag]:
            values = convention.findall(f"./{field_name}")
            if len(values) != 1 or not (values[0].text or "").strip():
                raise ValueError(f"selected convention {convention_id!r}/{field_name} is missing or ambiguous")
            token = (values[0].text or "").strip()
            if field_name in {"SourceCurrency", "TargetCurrency", "FixedCurrency"}:
                effective = token.upper()
            else:
                try:
                    # The field is a complete source index, not a family plus tenor.
                    # In particular, SOFR in USD-SOFR is not a QuantLib period.
                    effective = resolve_configured_index(
                        conventions_root, token, allow_overnight=True)[0].currency
                except (ValueError, KeyError, TypeError):
                    raise ValueError(f"selected XCCY index {token!r} has no unique currency resolution")
            if field_name == "Index":
                floating_currency = effective.upper()
            add(segment_type, convention_id, quote_ids, "conventionsFile", field_name,
                token, f"{convention_tag}[Id='{convention_id}']/{field_name}",
                convention_hash, effective,
                "index" if field_name in {"FlatIndex", "SpreadIndex", "Index"} else "currency")
        for field_name in ("DiscountCurve", "ProjectionCurveDomestic", "ProjectionCurveForeign"):
            fields = segment.findall(f"./{field_name}")
            if not fields:
                continue
            if len(fields) != 1:
                raise ValueError(f"selected XCCY segment {field_name} is ambiguous")
            token = (fields[0].text or "").strip()
            if not token:
                continue
            dependency_nodes = [node for node in ET.fromstring(config_raw).findall("./YieldCurves/YieldCurve")
                                if (node.findtext("./CurveId") or "").strip() == token]
            if len(dependency_nodes) == 1:
                dependency_currency = (dependency_nodes[0].findtext("./Currency") or "").strip().upper()
            elif (not dependency_nodes and floating_currency
                  and field_name in {"DiscountCurve", "ProjectionCurveForeign"}
                  and f"Yield/{floating_currency}/{token}" in available_references):
                dependency_currency = floating_currency
            else:
                raise ValueError(f"selected XCCY dependency curve {token!r} is missing or ambiguous")
            if len(dependency_currency) != 3:
                raise ValueError(f"selected XCCY dependency curve {token!r} has no currency")
            add(segment_type, convention_id, quote_ids, "curveConfigFile", field_name,
                token, f"YieldCurves/YieldCurve[CurveId='{curve_id}']/Segments/CrossCurrency[Type='{segment_type}']/{field_name}",
                config_hash, dependency_currency, "curve-reference")
            if dependency_nodes:
                add(segment_type, convention_id, quote_ids, "curveConfigFile", "Currency",
                    dependency_currency,
                    f"YieldCurves/YieldCurve[CurveId='{token}']/Currency",
                    config_hash, dependency_currency)
    return tuple(uses)
