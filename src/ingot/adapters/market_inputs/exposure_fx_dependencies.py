"""Selected ORE FX volatility yield-curve dependencies."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_requirements import selected_pair_key
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError


def selected_fx_smile_curve_references(
    config_root: ET.Element, role, pairs: set[str] | frozenset[str],
) -> frozenset[str]:
    """Return the configured yield references needed by selected FX smiles.

    A smile's foreign/domestic curves are sourced from its FX volatility
    definition, not inferred from the trade's bought/sold currencies. Only
    pair mappings selected by the supplied ORE market role are considered.
    """
    mapping = role.objects["FxVolatilities"].values
    definitions: dict[str, list[ET.Element]] = {}
    for node in config_root.findall("./FXVolatilities/FXVolatility"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        if curve_id:
            definitions.setdefault(curve_id, []).append(node)
    yield_definitions: dict[str, list[str]] = {}
    for node in config_root.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        currency = (node.findtext("./Currency") or "").strip().upper()
        if curve_id and currency:
            yield_definitions.setdefault(curve_id, []).append(currency)
    result: set[str] = set()
    for pair in sorted(pairs):
        key = selected_pair_key(mapping, pair)
        if key is None:
            continue
        reference = mapping[key]
        parts = reference.split("/")
        if len(parts) != 4 or parts[:3] != ["FXVolatility", key[:3], key[3:]]:
            raise ExposureMarketAssemblyError(
                f"selected FX volatility reference {reference!r} differs from {key!r}")
        matches = definitions.get(parts[-1], [])
        if len(matches) != 1:
            raise ExposureMarketAssemblyError(
                f"selected FX volatility definition {parts[-1]!r} is missing or duplicated")
        node = matches[0]
        dimension = (node.findtext("./Dimension") or "").strip().casefold()
        if dimension != "smile":
            continue
        foreign = (node.findtext("./FXForeignCurveID") or "").strip()
        domestic = (node.findtext("./FXDomesticCurveID") or "").strip()
        if not foreign or not domestic or foreign == domestic:
            raise ExposureMarketAssemblyError(
                f"selected FX smile {parts[-1]!r} lacks distinct foreign/domestic curves")
        expected = ((foreign, key[:3]), (domestic, key[3:]))
        for yield_reference, currency in expected:
            yield_parts = yield_reference.split("/")
            if (len(yield_parts) != 3 or yield_parts[0] != "Yield"
                    or yield_parts[1].upper() != currency
                    or yield_definitions.get(yield_parts[2]) != [currency]):
                raise ExposureMarketAssemblyError(
                    f"selected FX smile curve reference {yield_reference!r} is invalid for {key}")
        result.update((foreign, domestic))
    return frozenset(result)


__all__ = ["selected_fx_smile_curve_references"]
