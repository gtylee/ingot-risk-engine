"""Resolve the selected source FX-forward sensitivity nodes."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.market_risk import MarketRiskAudit
from ingot.domain import RunRequest
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole
from ingot.ore_definitions.sensitivity import SensitivityDefinitions, parse_sensitivity_xml
from ingot.risk_factors import (BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry,
                                QuoteKey, RiskFactorDefinition, RiskFactorKey,
                                RiskFactorRegistry)
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_sensitivity import ResolvedSensitivity, resolve_sensitivity
from ingot.conventions.indices import resolve_index


@dataclass(frozen=True, slots=True)
class MarketRiskSensitivitySelection:
    registry: RiskFactorRegistry
    sensitivity: ResolvedSensitivity
    selected_pairs: tuple[str, ...]
    configured_families: tuple[str, ...]
    excluded_risk_factors: tuple[str, ...]


def _parse_scoped_sensitivity(path: Path, selected_currencies: set[str],
                              needed_pairs: set[frozenset[str]],
                              selected_indices: set[str] | None = None) -> tuple[
                                  SensitivityDefinitions, tuple[str, ...], tuple[str, ...]]:
    """Keep only selected curve/spot nodes; retain omitted inputs in inventory."""
    selected_indices = set(selected_indices or ())
    source_root = ET.parse(path).getroot()
    if source_root.tag != "SensitivityAnalysis":
        raise UnsupportedSensitivityError("active sensitivity config must have SensitivityAnalysis root")
    families = tuple(child.tag for child in source_root
                     if child.tag not in {"ComputeGamma", "CrossGammaFilter",
                                          "UseSpreadedTermStructures", "ParConversionExcludes",
                                          "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"})
    inventory = []
    controls = {"ComputeGamma", "CrossGammaFilter", "UseSpreadedTermStructures",
                "ParConversionExcludes", "ParSensiRemoveFixing",
                "ParConversionMatrixRegularisation"}
    for family in source_root:
        if family.tag in controls:
            continue
        for entry in family:
            identity = ",".join(f"{name}={value}" for name, value in sorted(entry.attrib.items()))
            label = f"{family.tag}/{identity or entry.tag}"
            inventory.append(label)
            if entry.find("./ParConversion") is not None:
                inventory.append(f"{label}/control=ParConversion")

    scoped_root = ET.Element("SensitivityAnalysis")
    for control in ("ComputeGamma", "UseSpreadedTermStructures", "ParConversionExcludes",
                    "ParSensiRemoveFixing", "ParConversionMatrixRegularisation"):
        for node in source_root.findall(f"./{control}"):
            scoped_root.append(deepcopy(node))

    discount_section = source_root.find("./DiscountCurves")
    if discount_section is None:
        raise UnsupportedSensitivityError("active sensitivity config has no DiscountCurves section")
    scoped_discounts = ET.Element("DiscountCurves")
    for node in discount_section.findall("./DiscountCurve"):
        currency = (node.get("ccy") or "").strip()
        if currency not in selected_currencies:
            continue
        selected = deepcopy(node)
        for child in tuple(selected):
            if child.tag in {"ShiftType", "ShiftSize", "ShiftScheme"} and child.get("key"):
                if child.get("key") != "IR_FD":
                    raise UnsupportedSensitivityError(
                        f"selected discount risk has unsupported keyed override {child.get('key')!r}")
                selected.remove(child)
                inventory.append(f"DiscountCurves/ccy={currency}/key=IR_FD")
            elif child.tag == "ParConversion":
                selected.remove(child)
        scoped_discounts.append(selected)
    if not list(scoped_discounts):
        raise UnsupportedSensitivityError("active sensitivity config has no selected discount curve factors")
    scoped_root.append(scoped_discounts)

    prefixes = tuple(f"DiscountCurve/{ccy}" for ccy in selected_currencies)
    index_section = source_root.find("./IndexCurves")
    if selected_indices:
        if index_section is None:
            raise UnsupportedSensitivityError("active sensitivity config has no IndexCurves section")
        scoped_indices = ET.Element("IndexCurves")
        for node in index_section.findall("./IndexCurve"):
            index_name = (node.get("index") or "").strip()
            if index_name not in selected_indices:
                continue
            selected = deepcopy(node)
            for child in tuple(selected):
                if child.tag in {"ShiftType", "ShiftSize", "ShiftScheme"} and child.get("key"):
                    if child.get("key") != "IR_FD":
                        raise UnsupportedSensitivityError(
                            f"selected projection risk has unsupported keyed override {child.get('key')!r}")
                    selected.remove(child)
                    inventory.append(f"IndexCurves/index={index_name}/key=IR_FD")
                elif child.tag == "ParConversion":
                    selected.remove(child)
            scoped_indices.append(selected)
        if not list(scoped_indices):
            raise UnsupportedSensitivityError("active sensitivity config has no selected index-curve factors")
        scoped_root.append(scoped_indices)
        prefixes += tuple(f"IndexCurve/{index}" for index in selected_indices)

    if needed_pairs:
        fx_section = source_root.find("./FxSpots")
        if fx_section is None:
            raise UnsupportedSensitivityError("active sensitivity config has no FxSpots section")
        scoped_fx = ET.Element("FxSpots")
        for node in fx_section.findall("./FxSpot"):
            pair = (node.get("ccypair") or "").strip().upper()
            pair_key = frozenset((pair[:3], pair[3:])) if len(pair) == 6 else frozenset()
            if pair_key in needed_pairs:
                scoped_fx.append(deepcopy(node))
        if not list(scoped_fx):
            raise UnsupportedSensitivityError("active sensitivity config has no selected FX spot factors")
        scoped_root.append(scoped_fx)
        prefixes += tuple(f"FXSpot/{(node.get('ccypair') or '').strip().upper()}"
                          for node in scoped_fx)
    cross_source = source_root.find("./CrossGammaFilter")
    if cross_source is not None:
        selected_cross = ET.Element("CrossGammaFilter")
        for pair_node in cross_source.findall("./Pair"):
            pair_text = (pair_node.text or "").strip()
            parts = tuple(part.strip() for part in pair_text.split(","))
            if len(parts) != 2:
                raise UnsupportedSensitivityError("cross-gamma source pair must name two factor prefixes")
            if (any(prefix.startswith(parts[0]) or parts[0].startswith(prefix) for prefix in prefixes)
                    and any(prefix.startswith(parts[1]) or parts[1].startswith(prefix)
                            for prefix in prefixes)):
                selected_cross.append(deepcopy(pair_node))
            else:
                inventory.append(f"CrossGammaFilter/pair={pair_text}")
        if list(selected_cross):
            scoped_root.append(selected_cross)
    return (parse_sensitivity_xml(ET.tostring(scoped_root, encoding="unicode")),
            families, tuple(inventory))


def resolve_market_risk_sensitivity_scope(path: Path, audit: MarketRiskAudit | None,
                                          request: RunRequest,
                                          needed_pairs: set[frozenset[str]],
                                          needed_currencies: set[str],
                                          needed_indices: set[str] | None = None, *,
                                          pricing_role: ResolvedMarketRole | None = None,
                                          ) -> MarketRiskSensitivitySelection:
    needed_indices = set(needed_indices or ())
    definitions, families, inventory = _parse_scoped_sensitivity(
        Path(path), needed_currencies, needed_pairs, needed_indices)
    source_spots = {spot.risk_pair: spot for spot in (audit.spots if audit is not None else ())}
    selected_spots: dict[frozenset[str], object] = {}
    selected_discounts: dict[str, object] = {}
    selected_indices: dict[str, object] = {}
    for shift in definitions.shifts:
        if shift.family == "DiscountCurves":
            if shift.qualifier in selected_discounts:
                raise UnsupportedSensitivityError("duplicate selected discount risk entry")
            selected_discounts[shift.qualifier] = shift
        elif shift.family == "IndexCurves":
            if shift.qualifier in selected_indices:
                raise UnsupportedSensitivityError("multiple selected index curves cover one projection dependency")
            selected_indices[shift.qualifier] = shift
        elif shift.family == "FxSpots":
            pair = frozenset((shift.qualifier[:3].upper(), shift.qualifier[3:].upper()))
            if pair in selected_spots:
                raise UnsupportedSensitivityError("multiple configured FX risk nodes cover one trade dependency")
            selected_spots[pair] = shift
    missing_pairs = needed_pairs.difference(selected_spots)
    if missing_pairs:
        pair = sorted(next(iter(missing_pairs)))
        raise UnsupportedSensitivityError(
            f"active sensitivity config lacks an FX spot node for trade dependency {pair[0]}/{pair[1]}")
    missing_currencies = needed_currencies.difference(selected_discounts)
    if missing_currencies:
        raise UnsupportedSensitivityError(
            f"active sensitivity config lacks a discount curve node for {sorted(missing_currencies)[0]}")
    if definitions.use_spreaded_term_structures or definitions.par_sensi_remove_fixing is not None:
        raise UnsupportedSensitivityError("global sensitivity controls alter the selected valuation context")
    if definitions.par_conversion_matrix_regularisation != "Silent":
        raise UnsupportedSensitivityError("non-default par conversion regularisation is outside this node-risk scope")

    rate_keys = tuple(RiskFactorKey("DISCOUNT_CURVE", currency, {"pillar": tenor})
                      for currency, shift in selected_discounts.items() for tenor in shift.tenors)
    projection_keys = tuple(RiskFactorKey("INDEX_CURVE", index, {"tenor": tenor})
                            for index, shift in selected_indices.items() for tenor in shift.tenors)
    _role, curve_ids, forward_ids, _spots = _selected_mappings(
        request, risk_factor_keys=rate_keys + projection_keys, pricing_role=pricing_role)
    missing_curves = needed_currencies.difference(curve_ids)
    if missing_curves:
        raise UnsupportedInputError(
            f"selected pricing configuration has no discount curve for {sorted(missing_curves)[0]}")

    selected_shifts = [*selected_discounts.values(), *selected_indices.values()]
    registry_definitions = []
    layout_entries = []
    for currency, shift in selected_discounts.items():
        for position, tenor in enumerate(shift.tenors):
            key = RiskFactorKey("DISCOUNT_CURVE", currency, {"pillar": tenor})
            registry_definitions.append(RiskFactorDefinition(
                key, "zero_rate", "decimal", currency, "interest_rate",
                BuiltNodeKey(f"discount-curve/{curve_ids[currency]}/{currency}/{tenor}")))
            layout_entries.append(ORELayoutEntry(OREFactorLabel("DiscountCurve", currency, position), key))

    missing_indices = needed_indices.difference(selected_indices)
    if missing_indices:
        raise UnsupportedSensitivityError(
            f"active sensitivity config lacks an index curve node for {sorted(missing_indices)[0]}")
    for index, shift in selected_indices.items():
        curve_id = forward_ids.get(index)
        if not curve_id:
            raise UnsupportedInputError(
                f"selected pricing configuration has no forwarding curve for {index}")
        try:
            currency = resolve_index(index).currency
        except ValueError as exc:
            raise UnsupportedInputError(f"selected index {index!r} has unsupported conventions") from exc
        for position, tenor in enumerate(shift.tenors):
            key = RiskFactorKey("INDEX_CURVE", index, {"tenor": tenor})
            registry_definitions.append(RiskFactorDefinition(
                key, "zero_rate", "decimal", currency, "interest_rate",
                BuiltNodeKey(f"index-curve/{curve_id}/{index}/{tenor}")))
            layout_entries.append(ORELayoutEntry(OREFactorLabel("IndexCurve", index, position), key))

    selected_pairs = []
    for source_shift in selected_spots.values():
        pair_text = source_shift.qualifier.upper()
        spot = source_spots.get(pair_text)
        if spot is None or spot.source_quote is None or spot.source_value is None:
            raise UnsupportedSensitivityError(f"configured FX risk node {pair_text} has no raw source quote")
        key = RiskFactorKey("FX_SPOT", f"{pair_text[:3]}/{pair_text[3:]}")
        registry_definitions.append(RiskFactorDefinition(
            key, "spot", "quote_per_base", request.context.base_currency, "fx",
            QuoteKey(spot.source_quote)))
        layout_entries.append(ORELayoutEntry(OREFactorLabel("FXSpot", pair_text, 0), key))
        selected_shifts.append(source_shift)
        selected_pairs.append(pair_text)

    layout_version = "market-risk-configured-nodes-v1"
    registry = RiskFactorRegistry(registry_definitions,
                                  (ORELayout(layout_version, layout_entries),))
    scoped = replace(definitions, shifts=tuple(selected_shifts))
    resolved = resolve_sensitivity(scoped, registry, layout_version)
    selected_labels = {
        f"{shift.family}/{shift.qualifier_attribute}={shift.qualifier}"
        for shift in selected_shifts
    }
    excluded = tuple(sorted(set(label for label in inventory if label not in selected_labels)))
    return MarketRiskSensitivitySelection(registry, resolved, tuple(selected_pairs), families, excluded)
