"""Source role-driven market closure using verified configured curve recipes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    _build_curve_closure, _validate_selected_curve_roles,
)
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot, _market_quotes
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdClosure, ExposureUsdSources, build_exposure_usd_closure,
)
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources, _build_exposure_usd_and_cross_closure,
)
from ingot.adapters.market_inputs.exposure_usd6m import ExposureUsd6mClosure, _build_exposure_usd6m_from_source
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements, selected_pair_key


@dataclass(slots=True)
class SelectedExposureMarket:
    curves: Mapping[str, ql.YieldTermStructure]
    spots: Mapping[str, CcsFxSpot]
    curve_quote_hashes: Mapping[str, str]
    blockers: Mapping[str, str]
    curve_quote_evidence: Mapping[str, tuple[str, float]]
    source_usd: ExposureUsdClosure | None = None
    source_usd6m: ExposureUsd6mClosure | None = None


def _selected_spots(roles, paths, asof, refs, required_pairs):
    """Bind spot quote keys from selected roles and selected curve dependencies."""
    config = ET.parse(paths["curveConfigFile"]).getroot()
    selected_ids = {r.rsplit("/", 1)[-1] for r in refs}
    dependencies = set()
    for node in config.findall("./YieldCurves/YieldCurve"):
        if node.findtext("CurveId") not in selected_ids:
            continue
        for segment in node.findall("./Segments/CrossCurrency"):
            quote_id = (segment.findtext("SpotRate") or "").strip()
            parts = quote_id.split("/")
            if len(parts) == 4 and parts[:2] == ["FX", "RATE"]:
                dependencies.add("".join(parts[2:]))
    selected = {}
    for role in roles.values():
        mapping = role.objects["FxSpots"].values
        for pair in required_pairs | dependencies:
            key = selected_pair_key(mapping, pair)
            if key is None:
                continue
            reference = mapping[key]
            parts = reference.split("/")
            if len(parts) != 3 or parts[0] != "FX" or "".join(parts[1:]) != key:
                raise ExposureMarketAssemblyError(f"invalid selected FX spot reference {reference!r}")
            quote_id = f"FX/RATE/{parts[1]}/{parts[2]}"
            selected[reference] = (key, quote_id)
    quotes = _market_quotes(paths["marketDataFile"], asof,
                            {quote_id for _, quote_id in selected.values()})
    return {reference: CcsFxSpot(reference, pair, quote_id, quotes[quote_id])
            for reference, (pair, quote_id) in selected.items()}


def build_selected_exposure_market(paths, asof, roles, requirements: ExposurePortfolioRequirements,
                                   report_columns, *, include_simulation_index_curves=False):
    """Read source mappings; the assembly itself never assumes a currency pair."""
    refs = {
        reference
        for role_name, role in roles.items()
        for section, required_keys in (("DiscountingCurves", requirements.currencies),
                                       ("IndexForwardingCurves", requirements.indexes))
        for key, reference in role.objects[section].values.items()
        if (role_name != "simulation" or include_simulation_index_curves
            or requirements.cross_currency_swap or key in required_keys)
    }
    config = ET.parse(paths["curveConfigFile"]).getroot()
    _validate_selected_curve_roles(config, roles, tuple(sorted(refs)))
    if "CapFloor" in requirements.kinds:
        # Resolve independent stripping yield dependencies from the selected
        # cap/floor index, not the trade's collateral discount curve.
        from ingot.adapters.ore_capfloor_vol import capfloor_stripping_discount_reference
        for trade in ET.parse(paths["portfolioFile"]).getroot().findall("./Trade"):
            if trade.findtext("TradeType") != "CapFloor":
                continue
            leg = trade.find("./CapFloorData/LegData")
            currency = (leg.findtext("Currency") or "").strip()
            index = (leg.findtext("./FloatingLegData/Index") or "").strip()
            ref = roles["pricing"].objects["CapFloorVolatilities"].values.get(currency, "")
            nodes = [node for node in config.findall("./CapFloorVolatilities/CapFloorVolatility")
                     if node.findtext("CurveId") == ref.rsplit("/", 1)[-1]]
            if len(nodes) != 1 or nodes[0].findtext("IborIndex") != index:
                raise ExposureMarketAssemblyError("selected cap/floor volatility/stripping dependency differs")
            refs.add(capfloor_stripping_discount_reference(config, nodes[0], currency))
    report_refs = {ref for role, _, ref in report_columns if role in {"discount", "index"}}
    definitions = {node.findtext("CurveId"): node.findtext("Currency")
                   for node in config.findall("./YieldCurves/YieldCurve")}
    for reference in report_refs:
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Yield" or definitions.get(parts[2]) != parts[1]:
            raise ExposureMarketAssemblyError(f"invalid selected report curve reference {reference!r}")
    refs.update(report_refs)
    # The legacy multi-payment-period tenor basis helper remains a strictly
    # bounded source recipe. Keep its dependency identities together if selected.
    # The generic role closure handles other currencies and configurations.
    usd, usd6m = None, None
    existing, evidence = {}, {}
    special_projection = "Yield/USD/USD6M"
    special_cross = "Yield/USD/USD-IN-EUR"
    # The existing resettable cross-currency helper is selected only when its
    # exact configured reference is required. Generic QL basis helpers cannot
    # yet represent this resettable recipe or the tenor-payment override.
    if special_projection in refs or special_cross in refs:
        source = ExposureUsdSources(paths["curveConfigFile"], paths["conventionsFile"],
                                    paths["marketDataFile"], asof)
        try:
            if special_cross in refs:
                usd, cross = _build_exposure_usd_and_cross_closure(ExposureUsdInEurSources(
                    source.curveconfig, source.conventions, source.market, asof))
                if cross.source_sha256 != usd.source_sha256:
                    raise ValueError("selected resettable source curves differ")
                existing.update({"Yield/EUR/EUR1D": cross.eur1d,
                                 "Yield/EUR/EUR3M": cross.eur3m,
                                 "Yield/USD/USD3M": cross.usd3m,
                                 special_cross: cross.usd_in_eur})
                evidence["USD-IN-EUR"] = cross.quote_key_sha256
            else:
                usd = build_exposure_usd_closure(source)
            existing["Yield/USD/USD1D"] = usd.usd1d
            existing.setdefault("Yield/USD/USD3M", usd.usd3m)
            for curve_id in ("USD1D", "USD3M"):
                evidence[curve_id] = sha256("\n".join(
                    item.key for item in usd.pillars if item.curve == curve_id).encode()).hexdigest()
            if special_projection in refs:
                usd6m = _build_exposure_usd6m_from_source(
                    source, usd, existing["Yield/USD/USD3M"])
                existing[special_projection] = usd6m.usd6m
                evidence["USD6M"] = usd6m.quote_key_sha256
        except (ValueError, RuntimeError, ArithmeticError):
            if "CapFloor" in requirements.kinds:
                raise ExposureMarketAssemblyError("selected cap/floor source curve recipe is unsupported")
            usd, usd6m = None, None
            existing, evidence = {}, {}
    # Include configured dependency references when the bounded special
    # recipe is active, but not unrelated currencies on alternate markets.
    refs.update(existing)
    spots = _selected_spots(roles, paths, asof, refs, set(requirements.pairs))
    curves, blockers, hashes, residuals = _build_curve_closure(
        tuple(sorted(refs)), paths, asof, existing, spots)
    for reference, digest in hashes.items():
        curve_id = reference.rsplit("/", 1)[-1]
        if curve_id in evidence and evidence[curve_id] != digest:
            raise ExposureMarketAssemblyError(f"ambiguous selected curve id {curve_id}")
        evidence[curve_id] = digest
    by_reference = {reference: (digest, residuals[reference]) for reference, digest in hashes.items()}
    return SelectedExposureMarket(curves, spots, evidence, blockers, by_reference, usd, usd6m)
