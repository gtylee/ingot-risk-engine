"""FX-forward yield-curve assembly from selected ORE FX market roles."""
from __future__ import annotations

from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import validate_inccy_discount_reference
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.errors import UnsupportedInputError


def selected_native_discount_references(roles, market_config_file=None,
                                        currencies: set[str] | None = None, *,
                                        config_root: ET.Element) -> dict[str, str]:
    """Return ORE's ``inccy`` discount curve per fallback-dependent currency."""
    if currencies is not None and not currencies:
        return {}
    if market_config_file is not None:
        role = resolve_pricing_configuration(market_config_file, "inccy")
    else:
        role = roles.get("inccy") or roles.get("pricing")
        if role is None:
            raise ExposureMarketAssemblyError("selected FX curve has no pricing market role")
    selected = {}
    for raw_currency, reference in role.objects["DiscountingCurves"].values.items():
        currency = raw_currency.strip().upper()
        if currencies is not None and currency not in currencies:
            continue
        if currency in selected:
            raise ExposureMarketAssemblyError(
                f"selected inCcy discount role has duplicate currency {currency}")
        try:
            selected[currency] = validate_inccy_discount_reference(currency, reference, config_root)
        except UnsupportedInputError as exc:
            raise ExposureMarketAssemblyError(str(exc)) from exc
    missing = (currencies or set()) - selected.keys()
    if missing:
        raise ExposureMarketAssemblyError(
            f"selected inCcy configuration lacks discount curve for {sorted(missing)[0]}")
    return {currency: selected[currency] for currency in sorted(selected)}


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
    """Find known currencies of selected FX/basis segments with a blank discount ID."""
    result: set[str] = set()
    for reference in references:
        if not is_selected_fx_forward_curve(config_root, reference):
            continue
        curve_id = reference.rsplit("/", 1)[-1]
        curve = next(node for node in config_root.findall("./YieldCurves/YieldCurve")
                     if (node.findtext("./CurveId") or "").strip() == curve_id)
        currency = (curve.findtext("./Currency") or "").strip().upper()
        for segment in curve.findall("./Segments/CrossCurrency"):
            segment_type = (segment.findtext("./Type") or "").strip()
            if segment_type not in {"FX Forward", "Cross Currency Basis Swap"}:
                continue
            if (segment.findtext("./DiscountCurve") or "").strip():
                continue  # the explicit dependency is resolved by the source recipe
            if segment_type == "FX Forward":
                quote = (segment.findtext("./Quotes/Quote") or "").strip().split("/")
                if len(quote) != 5 or quote[:2] != ["FXFWD", "RATE"]:
                    raise ValueError(f"selected FX-forward segment on {curve_id!r} has invalid quote ID")
                source, target = quote[2].upper(), quote[3].upper()
            else:
                spot = (segment.findtext("./SpotRate") or "").strip().split("/")
                if len(spot) != 4 or spot[:2] != ["FX", "RATE"]:
                    raise ValueError(f"selected basis segment on {curve_id!r} has invalid spot ID")
                source, target = spot[2].upper(), spot[3].upper()
            if currency == source:
                result.add(target)
            elif currency == target:
                result.add(source)
            else:
                raise ValueError(f"selected FX-forward pair does not include {currency}")
    return frozenset(result)


def build_selected_fx_forward_curve(
    *, reference: str, asof, curve_config_file, conventions_file, market_file,
    fixings_file=None, fixing_selection=None,
    available_curves: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot], native_discount_references: Mapping[str, str],
):
    """Build a selected FX-forward curve, including ORE's empty-ID inCcy fallback."""
    return build_ccs_source_yield_curve(
        reference=reference, asof=asof, curve_config_file=curve_config_file,
        conventions_file=conventions_file, market_file=market_file,
        fixings_file=fixings_file, fixing_selection=fixing_selection,
        available_curves=available_curves,
        selected_spots=selected_spots,
        native_discount_references=native_discount_references,
    )


__all__ = ["build_selected_fx_forward_curve", "is_selected_fx_forward_curve",
           "selected_fx_forward_known_currencies", "selected_native_discount_references"]
