"""Source-bound selected yield curves for ordinary MarketRisk reports."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot, _market_quotes
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources, build_exposure_usd_closure, _usd_curve_economic_signature,
)
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.ore_helper_fixings import fixing_policy_request
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk_ordinary_pricing import MarketRiskOrdinaryPricing
from ingot.conventions.indices import resolve_index


@dataclass(frozen=True, slots=True)
class OrdinaryCurveSourceDependencies:
    curves: Mapping[str, ql.YieldTermStructure]
    blockers: Mapping[str, str]
    quote_sha256: Mapping[str, str]


def _verified_report_recipe(spec) -> bool:
    """Recognize only the public OIS, vanilla swap, and GBP compounded basis recipes."""
    segment_types = frozenset(segment.segment_type for segment in spec.helper_segments)
    if segment_types in {
        frozenset({"OIS"}),
        frozenset({"Deposit", "OIS"}),
        frozenset({"Deposit", "FRA", "Swap"}),
    }:
        return True
    if not segment_types or not segment_types <= {"Deposit", "Tenor Basis Swap"}:
        return False
    basis_segments = tuple(item for item in spec.helper_segments
                           if item.segment_type == "Tenor Basis Swap")
    if len(basis_segments) != 1:
        return False
    basis = basis_segments[0].tenor_basis
    if (basis is None or basis.subperiod_coupon_type.casefold() != "compounding"
            or not basis.spread_on_receive or basis.include_spread):
        return False
    try:
        pay = resolve_index(basis.pay_index)
        receive = resolve_index(basis.receive_index)
    except ValueError:
        return False
    # Match each declared payment frequency to the typed index tenor. This
    # admits the verified 6M-pay/3M-receive helper and excludes the USD6M
    # 6M/6M override that is still outside the acceptance slice.
    return (
        pay.currency == receive.currency == spec.currency
        and basis.pay_frequency == pay.tenor
        and basis.receive_frequency == receive.tenor
    )


def _verified_usd6m_report_recipe(spec) -> bool:
    """Recognize the source-bound USD6M compounded-frequency override only."""
    if (spec.curve_id != "USD6M" or spec.currency != "USD"
            or spec.interpolation_variable.casefold() != "discount"
            or spec.interpolation_method.casefold() != "loglinear"
            or spec.day_counter.casefold() not in {"a365", "actual/365 (fixed)"}
            or spec.discount_curve_id != "USD1D"):
        return False
    segments = {item.segment_type: item for item in spec.helper_segments}
    if set(segments) != {"Deposit", "FRA", "Tenor Basis Swap"}:
        return False
    basis = segments["Tenor Basis Swap"].tenor_basis
    if (basis is None or basis.pay_index != "USD-LIBOR-6M"
            or basis.receive_index != "USD-LIBOR-3M"
            or basis.pay_frequency != "6M" or basis.receive_frequency != "6M"
            or not basis.spread_on_receive or basis.include_spread
            or basis.subperiod_coupon_type.casefold() != "compounding"
            or segments["Tenor Basis Swap"].projection_curve_pay != "USD6M"
            or segments["Tenor Basis Swap"].projection_curve_receive != "USD3M"
            or segments["Deposit"].projection_curve != "USD6M"
            or segments["FRA"].projection_curve != "USD6M"):
        return False
    return True


def _is_verified_bma_report_recipe(curve_config_file, curve_id: str,
                                   currency: str) -> bool:
    """Recognize only the stock USD-SIFMA source recipe built below.

    The generic curve-spec resolver does not model ORE's BMA Basis Swap
    helper, so this identity check admits only the exact curve shape handled
    by the source-bound CCS builder. The builder remains responsible for
    validating conventions, selected quotes, fixings, dependencies and
    calibration residuals.
    """
    try:
        root = ET.parse(curve_config_file).getroot()
    except (OSError, ET.ParseError):
        return False
    matches = [node for node in root.findall("./YieldCurves/YieldCurve")
               if (node.findtext("./CurveId") or "").strip() == curve_id]
    if len(matches) != 1:
        return False
    node = matches[0]
    segments = node.findall("./Segments/*")
    return (
        curve_id == "USDBMA"
        and currency.upper() == "USD"
        and (node.findtext("./Currency") or "").strip().upper() == currency.upper()
        and len(segments) == 1
        and segments[0].tag == "Simple"
        and (segments[0].findtext("./Type") or "").strip() == "BMA Basis Swap"
    )


def _verified_gbp_in_eur_report_recipe(curve_config_file, curve_id: str,
                                       currency: str) -> tuple[str, ...] | None:
    """Return the configured dependencies for the selected GBP-in-EUR curve.

    The supported slice is the pinned source recipe with one FX-forward
    segment and one EUR/GBP basis segment. All currency, spot, and dependency
    values are read from the selected curve and conventions, never inferred
    from the curve identifier.
    """
    try:
        root = ET.parse(curve_config_file).getroot()
    except (OSError, ET.ParseError):
        return None
    matches = [node for node in root.findall("./YieldCurves/YieldCurve")
               if (node.findtext("./CurveId") or "").strip() == curve_id]
    if len(matches) != 1:
        return None
    curve = matches[0]
    if ((curve.findtext("./Currency") or "").strip().upper() != currency.upper()
            or currency.upper() != "GBP"):
        return None
    segments = curve.findall("./Segments/CrossCurrency")
    if len(segments) != 2:
        return None
    by_type = {(node.findtext("./Type") or "").strip(): node for node in segments}
    if set(by_type) != {"FX Forward", "Cross Currency Basis Swap"}:
        return None
    fx, basis = by_type["FX Forward"], by_type["Cross Currency Basis Swap"]
    spot = (fx.findtext("./SpotRate") or "").strip()
    discount = (fx.findtext("./DiscountCurve") or "").strip()
    basis_spot = (basis.findtext("./SpotRate") or "").strip()
    basis_discount = (basis.findtext("./DiscountCurve") or "").strip()
    domestic = (basis.findtext("./ProjectionCurveDomestic") or "").strip()
    foreign = (basis.findtext("./ProjectionCurveForeign") or "").strip()
    if (not spot.startswith("FX/RATE/") or spot != basis_spot or not discount
            or discount != basis_discount or not domestic or not foreign):
        return None
    quote_ids = tuple((node.text or "").strip() for segment in segments
                      for node in segment.findall("./Quotes/Quote"))
    if (not quote_ids or len(set(quote_ids)) != len(quote_ids)
            or any(not value for value in quote_ids)):
        return None
    spot_parts = spot.split("/")
    if (len(spot_parts) != 4 or spot_parts[0:2] != ["FX", "RATE"]
            or "GBP" not in {spot_parts[2].upper(), spot_parts[3].upper()}):
        return None
    fx_quotes = tuple((node.text or "").strip()
                      for node in fx.findall("./Quotes/Quote"))
    if any((parts := value.split("/"))[:4] != ["FXFWD", "RATE", spot_parts[2], spot_parts[3]]
           for value in fx_quotes):
        return None
    return tuple(sorted({
        f"Yield/{currency.upper()}/{domestic}",
        f"Yield/{spot.split('/')[2]}/{discount}",
        f"Yield/{spot.split('/')[2]}/{foreign}",
    }))


def build_ordinary_curve_source_dependencies(
    pricing: MarketRiskOrdinaryPricing,
    selected: tuple[tuple[str, str, str], ...],
    configuration: str,
) -> OrdinaryCurveSourceDependencies:
    """Bind selected report curves to the ordinary market or verified helpers.

    Source helpers are built only for selected Yield, discount, or index
    references whose typed recipe is inside the verified contract above. No
    exposure or sensitivity market is assembled here.
    """
    request = pricing.scope.request
    report_role = resolve_pricing_configuration(request.market_config_file, configuration)
    ordinary_role = resolve_pricing_configuration(request.market_config_file,
                                                  request.market_configuration)
    existing: dict[str, ql.YieldTermStructure] = {}
    market = pricing.pricing_market
    for section, bank in (
        ("DiscountingCurves", market.discount_curves),
        ("IndexForwardingCurves", market.forwarding_curves),
    ):
        ordinary_mapping = ordinary_role.objects[section].values
        for name, reference in report_role.objects[section].values.items():
            if ordinary_mapping.get(name) == reference and name in bank:
                existing[reference] = bank[name]

    targets = tuple(sorted({reference for role, _, reference in selected
                            if role in {"yield", "index", "discount"} and reference not in existing}))
    blockers: dict[str, str] = {}
    supported: list[str] = []
    usd6m_supported: list[str] = []
    gbp_xccy_supported: dict[str, tuple[str, ...]] = {}
    ordinary_role = resolve_pricing_configuration(request.market_config_file,
                                                  request.market_configuration)
    source_request = fixing_policy_request(
        request.fixing_selection, curve_config_file=request.curve_config_file,
        conventions_file=request.conventions_file,
        fixing_data_file=request.fixing_data_file,
    )
    for reference in targets:
        fields = reference.split("/")
        if len(fields) != 3 or fields[0] != "Yield":
            blockers[reference] = "selected report dependency is not a Yield reference"
            continue
        gbp_dependencies = _verified_gbp_in_eur_report_recipe(
            request.curve_config_file, fields[2], fields[1])
        bma_recipe = _is_verified_bma_report_recipe(
            request.curve_config_file, fields[2], fields[1])
        try:
            spec = resolve_curve_specs(source_request, {fields[2]}).get(fields[2])
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            if not bma_recipe and gbp_dependencies is None:
                blockers[reference] = f"selected source recipe is not typed for this report slice: {exc}"
                continue
            spec = None
        if spec is None and not bma_recipe and gbp_dependencies is None:
            blockers[reference] = "selected source recipe is not typed for this report slice"
            continue
        if spec is None and bma_recipe:
            # The BMA identity is checked against the selected curve config;
            # _build_curve_closure constructs it from the same source and
            # fails closed on missing USD3M dependency, quotes or fixings.
            pass
        elif spec is not None and spec.currency != fields[1]:
            blockers[reference] = "selected source recipe identity differs from the Yield reference"
            continue
        selected_keys = tuple((role, name) for role, name, selected_reference in selected
                              if role in {"yield", "index", "discount"} and selected_reference == reference)
        if len(selected_keys) != 1:
            blockers[reference] = "selected report curve identity is ambiguous"
            continue
        role, selected_name = selected_keys[0]
        section = ("IndexForwardingCurves" if role == "index" else
                   "DiscountingCurves" if role == "discount" else "YieldCurves")
        if (report_role.objects[section].values.get(selected_name) != reference
                or ordinary_role.objects[section].values.get(selected_name) != reference):
            blockers[reference] = "selected report curve differs from the ordinary pricing market mapping"
            continue
        usd6m_recipe = spec is not None and _verified_usd6m_report_recipe(spec)
        if (gbp_dependencies is not None):
            gbp_xccy_supported[reference] = gbp_dependencies
        elif not bma_recipe and not usd6m_recipe and not _verified_report_recipe(spec):
            blockers[reference] = "selected helper family is outside the verified report recipe contract"
            continue
        if gbp_dependencies is None:
            (usd6m_supported if usd6m_recipe else supported).append(reference)

    if not supported and not usd6m_supported and not gbp_xccy_supported:
        return OrdinaryCurveSourceDependencies(
            MappingProxyType(existing), MappingProxyType(blockers), MappingProxyType({}))

    # Include already-built selected role curves in the closure so typed
    # helper dependencies (for example the USD3M BMA companion) can resolve.
    curves = dict(existing)
    quote_hashes: dict[str, str] = {}
    if supported:
        references = tuple(sorted(set(existing) | set(supported)))
        curves, build_blockers, quote_hashes, _ = _build_curve_closure(
            references, request.source_files, pricing.result.context.asof, existing, {},
            fixing_selection=request.fixing_selection,
        )
        for reference in supported:
            if reference not in curves:
                blockers[reference] = build_blockers.get(
                    reference, "selected source helper did not construct the requested curve")
    for reference in usd6m_supported:
        try:
            sources = ExposureUsdSources(
                request.curve_config_file, request.conventions_file,
                request.market_data_file, pricing.result.context.asof)
            usd = build_exposure_usd_closure(sources)
            # If the selected ordinary pricing market already built either
            # dependency, require exact source-node identity before reusing
            # the raw-source helper route.
            for dependency, selected_curve in (("Yield/USD/USD1D", usd.usd1d),
                                               ("Yield/USD/USD3M", usd.usd3m)):
                existing_curve = existing.get(dependency)
                if (existing_curve is not None
                        and _usd_curve_economic_signature(existing_curve)
                        != _usd_curve_economic_signature(selected_curve)):
                    raise ValueError(f"selected USD6M dependency {dependency} differs from source")
            built = build_exposure_usd6m_closure(sources, base=usd, usd3m=usd.usd3m)
            curves[reference] = built.usd6m
            quote_hashes[reference] = built.quote_key_sha256
        except (ValueError, RuntimeError, KeyError, TypeError, ArithmeticError) as exc:
            blockers[reference] = f"selected USD6M source helper failed: {exc}"
    for reference in supported:
        if reference not in curves:
            blockers.setdefault(reference, "selected source helper did not construct the requested curve")
    for reference, dependencies in gbp_xccy_supported.items():
        try:
            curve_config = ET.parse(request.curve_config_file).getroot()
            selected_curve = next(node for node in curve_config.findall("./YieldCurves/YieldCurve")
                                  if (node.findtext("./CurveId") or "").strip()
                                  == reference.rsplit("/", 1)[-1])
            spot_nodes = [node for node in selected_curve.findall("./Segments/CrossCurrency/SpotRate")
                          if (node.text or "").strip()]
            if not spot_nodes or len({(node.text or "").strip() for node in spot_nodes}) != 1:
                raise ValueError("selected GBP curve has ambiguous FX spot references")
            spot_id = (spot_nodes[0].text or "").strip()
            parts = spot_id.split("/")
            if len(parts) != 4 or parts[:2] != ["FX", "RATE"]:
                raise ValueError("selected GBP curve has an invalid FX spot identifier")
            pair = "".join(parts[2:]).upper()
            spot_reference = f"FX/{parts[2].upper()}/{parts[3].upper()}"
            spot_value = _market_quotes(request.market_data_file, pricing.result.context.asof,
                                        {spot_id})[spot_id]
            spot = CcsFxSpot(spot_reference, pair, spot_id, spot_value)
            references = tuple(sorted(set(existing) | {reference} | set(dependencies)))
            built, build_blockers, hashes, _ = _build_curve_closure(
                references, request.source_files, pricing.result.context.asof,
                curves, {spot.reference: spot}, fixing_selection=request.fixing_selection)
            if reference not in built:
                raise ValueError(build_blockers.get(reference,
                                                    "selected cross-currency curve was not built"))
            curves.update(built)
            quote_hashes.update(hashes)
            quote_hashes[reference] = hashes.get(reference, "")
            blockers.pop(reference, None)
        except (ValueError, RuntimeError, KeyError, TypeError, ArithmeticError, StopIteration) as exc:
            blockers[reference] = f"selected GBP cross-currency source helper failed: {exc}"
    return OrdinaryCurveSourceDependencies(
        MappingProxyType(curves), MappingProxyType(blockers), MappingProxyType(quote_hashes))


__all__ = ["OrdinaryCurveSourceDependencies", "build_ordinary_curve_source_dependencies"]
