"""Preflight source declarations for resettable cross-currency curve recipes."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.ore_cross_currency_declarations import (
    ConfiguredCrossCurrencySegment, validate_resettable_cross_currency_declarations,
)
from ingot.errors import UnsupportedInputError
from ingot.sensitivity.types import UnsupportedSensitivityError


def _field(node: ET.Element, tag: str) -> str:
    children = node.findall(f"./{tag}")
    if len(children) != 1 or not (children[0].text or "").strip():
        raise UnsupportedInputError(f"selected cross-currency segment needs one {tag}")
    return (children[0].text or "").strip()


def _convention(root: ET.Element, tag: str, identifier: str) -> ET.Element:
    matches = [node for node in root.findall(f"./{tag}")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(f"selected {tag} convention {identifier!r} is missing or duplicated")
    return matches[0]


def validate_resettable_ccs_source_declarations(
    curve_node: ET.Element, conventions: ET.Element, asof: date,
) -> None:
    """Reject unsupported conventions and quote axes before loading market quotes."""
    segments = curve_node.findall("./Segments/CrossCurrency")
    fx_nodes = [node for node in segments if _field(node, "Type") == "FX Forward"]
    basis_nodes = [node for node in segments
                   if _field(node, "Type") == "Cross Currency Basis Swap"]
    if len(fx_nodes) != 1 or len(basis_nodes) != 1:
        return
    fx_node, basis_node = fx_nodes[0], basis_nodes[0]
    basis_convention = _convention(conventions, "CrossCurrencyBasis", _field(basis_node, "Conventions"))
    resettable = (basis_convention.findtext("./IsResettable") or "N").strip().casefold()
    if resettable not in {"y", "yes", "true", "1"}:
        return
    fx_convention = _convention(conventions, "FX", _field(fx_node, "Conventions"))
    fx_fields = {child.tag: (child.text or "").strip() for child in fx_convention}
    basis_fields = {child.tag: (child.text or "").strip() for child in basis_convention}
    fx_segment = ConfiguredCrossCurrencySegment(
        "FX Forward", _field(fx_node, "Conventions"),
        tuple((quote.text or "").strip() for quote in fx_node.findall("./Quotes/Quote")),
        (fx_node.findtext("./DiscountCurve") or "").strip(), _field(fx_node, "SpotRate"),
    )
    basis_segment = ConfiguredCrossCurrencySegment(
        "Cross Currency Basis Swap", _field(basis_node, "Conventions"),
        tuple((quote.text or "").strip() for quote in basis_node.findall("./Quotes/Quote")),
        (basis_node.findtext("./DiscountCurve") or "").strip(), _field(basis_node, "SpotRate"),
        _field(basis_node, "ProjectionCurveDomestic"),
        _field(basis_node, "ProjectionCurveForeign"),
    )
    try:
        validate_resettable_cross_currency_declarations(
            asof=ql.Date.from_date(asof), fx_segment=fx_segment,
            basis_segment=basis_segment, fx_fields=fx_fields, basis_fields=basis_fields,
        )
    except UnsupportedSensitivityError as exc:
        raise UnsupportedInputError(str(exc)) from exc


__all__ = ["validate_resettable_ccs_source_declarations"]
