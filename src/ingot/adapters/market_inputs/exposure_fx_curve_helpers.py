"""FX-forward yield-curve assembly from selected ORE FX market roles."""
from __future__ import annotations

from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.ore_market_selection import resolve_pricing_configuration


def selected_native_discount_references(roles, market_config_file=None,
                                        currencies: set[str] | None = None) -> dict[str, str]:
    """Return ORE's ``inccy`` discount curve per known currency."""
    if market_config_file is not None:
        role = resolve_pricing_configuration(market_config_file, "inccy")
    else:
        role = roles.get("inccy") or roles.get("pricing")
        if role is None:
            from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError
            raise ExposureMarketAssemblyError("selected FX curve has no pricing market role")
    selected = {currency.strip().upper(): reference
                for currency, reference in role.objects["DiscountingCurves"].values.items()}
    if currencies is None:
        return selected
    missing = currencies - selected.keys()
    if missing:
        raise ExposureMarketAssemblyError(
            f"selected inCcy configuration lacks discount curve for {sorted(missing)[0]}")
    return {currency: selected[currency] for currency in sorted(currencies)}


def is_selected_fx_forward_curve(config_root: ET.Element, reference: str) -> bool:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Yield":
        return False
    matches = [node for node in config_root.findall("./YieldCurves/YieldCurve")
               if (node.findtext("./CurveId") or "").strip() == parts[-1]
               and (node.findtext("./Currency") or "").strip().upper() == parts[1].upper()]
    return (len(matches) == 1 and any(
        (segment.findtext("./Type") or "").strip() == "FX Forward"
        for segment in matches[0].findall("./Segments/CrossCurrency")))


def selected_fx_forward_known_currencies(config_root: ET.Element,
                                         references) -> frozenset[str]:
    """Find each known currency used by a selected ORE FX-forward segment."""
    result: set[str] = set()
    for reference in references:
        if not is_selected_fx_forward_curve(config_root, reference):
            continue
        curve_id = reference.rsplit("/", 1)[-1]
        curve = next(node for node in config_root.findall("./YieldCurves/YieldCurve")
                     if (node.findtext("./CurveId") or "").strip() == curve_id)
        currency = (curve.findtext("./Currency") or "").strip().upper()
        for segment in curve.findall("./Segments/CrossCurrency"):
            if (segment.findtext("./Type") or "").strip() != "FX Forward":
                continue
            quote = (segment.findtext("./Quotes/Quote") or "").strip().split("/")
            if len(quote) != 5 or quote[:2] != ["FXFWD", "RATE"]:
                raise ValueError(f"selected FX-forward segment on {curve_id!r} has invalid quote ID")
            source, target = quote[2].upper(), quote[3].upper()
            if currency == source:
                result.add(target)
            elif currency == target:
                result.add(source)
            else:
                raise ValueError(f"selected FX-forward pair does not include {currency}")
    return frozenset(result)


def build_selected_fx_forward_curve(
    *, reference: str, asof, curve_config_file, conventions_file, market_file,
    fixings_file=None, available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot], native_discount_references: Mapping[str, str],
):
    """Build a selected FX-forward curve, including ORE's empty-ID inCcy fallback."""
    return build_ccs_source_yield_curve(
        reference=reference, asof=asof, curve_config_file=curve_config_file,
        conventions_file=conventions_file, market_file=market_file,
        fixings_file=fixings_file, available_curves=available_curves,
        selected_spots=selected_spots,
        native_discount_references=native_discount_references,
    )


__all__ = ["build_selected_fx_forward_curve", "is_selected_fx_forward_curve",
           "selected_fx_forward_known_currencies", "selected_native_discount_references"]
