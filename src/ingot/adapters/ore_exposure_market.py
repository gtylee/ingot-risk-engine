"""Diagnostic market assembly for unchanged pinned Exposure ORE entrypoints.

This is a market stage, not an analytic/report route. It binds only curves
whose source-built recipes have been independently checked; absent products
and market objects remain explicit dependencies.
"""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_exposure_source import (
    ExposureSimulationSource, ExposureSourceError, resolve_exposure_source_files,
)
from ingot.ore_definitions.curves import CurvesRequest, UnsupportedCurvesReport, _selected_columns
from ingot.reports.ore_request import OreReportRequestError
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.product_inputs.raw_capfloor import (
    RawUsdCapFloorCase, assert_raw_capfloor_sources_unchanged,
    read_raw_usd_capfloor_case,
)
from ingot.adapters.product_inputs.raw_capfloor_cubic import build_raw_usd_cubic_optionlets
from ingot.adapters.market_inputs.exposure_fx_vol import (ExposureFxVolSources,
                              build_exposure_eurusd_fx_vol)
from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    build_exposure_ccs_calibration_market,
)
from ingot.adapters.ore_exposure_market_ccs import ccs_calibration_market_summary
from ingot.adapters.ore_exposure_eur6m import build_exposure_eur6m_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import ExposureUsdInEurSources, build_exposure_usd_in_eur_closure
from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly, ExposureMarketAssemblyError, ExposureRoleMarket,
)


# These are byte identities of the five unchanged ORE bf423b2b Exposure
# entrypoints and portfolios. The diagnostic does not interpret edited runs.
_PINNED_ENTRYPOINTS = {
    "fx": ("762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3",
           "c0003e6b9d4f4701a0a39a6bd0a6aab30f89b6dddc1059ab55eee0762f9e0660"),
    "fra": ("94bb9bd14db6771c6e25bf5b640829be699bf9b3bae1131107c5e589b87bbb79",
            "32df95b84d0e42a5498dc88dd8505f50711b98ae13178de072162b208fdadc87"),
    "capfloor": ("e906bfdb16c73b4de14d1032aa42d5a9aa4a9ccb6f7a9b97bb1bca440ccd4882",
                 "1e4c7fd6a11e9ea024f0639a7c213ce1a7ad20fb4dd0a3a91a0bf3ed234756a6"),
    "ccs": ("d2e4f19e20ef226f4b197471bb40be35a02df6fd3631384a4923db7c37429ed4",
            "42d5eebd7d8ec7926571312009419703968c983d4b595c003f6dfcbfa1cdde73"),
    "swaption": ("32b42ea8f6b9ac8cdb3be6aa83132f55912f9d975dd91c89561b178227787ad4",
                 "fe96de15ecbec7428da5b3e12006cd03da28897f4ee4fb274b829098a5ca9d66"),
}
_PINNED_MARKET_CONFIG_SHA256 = "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433"
_PINNED_FIXINGS_SHA256 = "3278d52f4fc1d8befe98273c20bc5b89f2f5684b593cf96b95ea47f6cd11b9f7"
_PINNED_ENGINES_SHA256 = "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d"




def _requirements(portfolio: Path) -> tuple[set[str], set[str], set[str], set[str]]:
    root = ET.fromstring(portfolio.read_bytes())
    if root.tag != "Portfolio":
        raise ExposureMarketAssemblyError("Portfolio root is required")
    currencies: set[str] = set()
    indexes: set[str] = set()
    pairs: set[str] = set()
    kinds: set[str] = set()
    for trade in root.findall("./Trade"):
        kind = (trade.findtext("TradeType") or "").strip()
        if not kind:
            raise ExposureMarketAssemblyError("TradeType is missing")
        kinds.add(kind)
        trade_currencies = {(node.text or "").strip().upper() for node in trade.iter("Currency") if (node.text or "").strip()}
        currencies.update(trade_currencies)
        indexes.update((node.text or "").strip() for node in trade.iter("Index") if (node.text or "").strip())
        if kind == "Swap" and len(trade_currencies) > 1:
            if len(trade_currencies) != 2:
                raise ExposureMarketAssemblyError("multi-currency Swap has more than two currencies")
            pairs.add("".join(sorted(trade_currencies)))
        bought = (trade.findtext("./FxForwardData/BoughtCurrency") or trade.findtext("./FxOptionData/BoughtCurrency") or "").strip().upper()
        sold = (trade.findtext("./FxForwardData/SoldCurrency") or trade.findtext("./FxOptionData/SoldCurrency") or "").strip().upper()
        if kind in {"FxForward", "FxOption"}:
            if len(bought) != 3 or len(sold) != 3 or bought == sold:
                raise ExposureMarketAssemblyError(f"{kind} has invalid currency pair")
            currencies.update((bought, sold))
            pairs.add(bought + sold)
    if not kinds:
        raise ExposureMarketAssemblyError("Portfolio has no trades")
    # NPV reporting is in the original EUR base currency, so every non-EUR
    # local currency also requires a source FX conversion even without an FX trade.
    pairs.update("EUR" + currency for currency in currencies if currency != "EUR")
    return currencies, indexes, pairs, kinds


def _curves_report_blockers(
    request: CurvesRequest | None,
    columns: tuple[tuple[str, str, str], ...],
    request_error: str,
    available: Mapping[str, ql.YieldTermStructure],
) -> tuple[str, ...]:
    if request is None:
        return (request_error,) if request_error else ()
    if request_error:
        return (request_error,)
    missing = []
    if request.output_todays_market_calibration:
        missing.append("curves: requested todays-market calibration report is unavailable")
    for role, name, reference in columns:
        if role not in {"discount", "index"}:
            missing.append(f"curves: unsupported {role} object {name}:{reference}")
        elif reference not in available:
            missing.append(f"curves: unbuilt {role} object {name}:{reference}")
    return tuple(missing)


def assemble_exposure_market(
    ore_xml: Path, *, capfloor_case: RawUsdCapFloorCase | None = None,
    include_simulation_index_curves: bool = False,
) -> ExposureMarketAssembly:
    """Build supported source curves, then bind required objects per ORE role.

    Missing objects are returned as diagnostics. This function does not price,
    simulate, activate analytics or write any ORE report.
    """
    entrypoint = Path(ore_xml).resolve()
    ore_bytes = entrypoint.read_bytes()
    ore_digest = sha256(ore_bytes).hexdigest()
    root = ET.fromstring(ore_bytes)
    if root.tag != "ORE":
        raise ExposureMarketAssemblyError("ORE root is required")
    try:
        report_request = read_ore_report_request(root)
        case = entrypoint.stem.removeprefix("ore_")
        pinned = _PINNED_ENTRYPOINTS.get(case)
        if pinned is None or ore_digest != pinned[0]:
            raise ExposureMarketAssemblyError(
                "source oreXml differs from the pinned Exposure fixture; "
                "modified or unsupported Exposure entrypoint or input source")
        asof, source_files, simulation_source = resolve_exposure_source_files(
            entrypoint, root, report_request)
    except ExposureMarketAssemblyError:
        raise
    except (ExposureSourceError, OreReportRequestError) as exc:
        raise ExposureMarketAssemblyError(str(exc)) from exc
    paths = {name: path for name, path in source_files.items() if name != "simulationFile"}
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    digests["oreXml"] = ore_digest
    if (digests["portfolioFile"] != pinned[1]
            or digests["marketConfigFile"] != _PINNED_MARKET_CONFIG_SHA256
            or digests["fixingDataFile"] != _PINNED_FIXINGS_SHA256
            or digests["pricingEnginesFile"] != _PINNED_ENGINES_SHA256):
        raise ExposureMarketAssemblyError("modified or unsupported Exposure entrypoint or input source")
    if case != "capfloor" and capfloor_case is not None:
        raise ExposureMarketAssemblyError("a CapFloor contract was supplied for another portfolio")
    curves_request = None
    curve_columns = ()
    curve_request_error = ""
    curves_analytic = report_request.by_name.get("curves")
    if curves_analytic is not None:
        try:
            if curves_analytic.active:
                curves_request = CurvesRequest.from_parameters(curves_analytic.parameters)
                curve_columns = _selected_columns(
                    paths["marketConfigFile"].read_bytes(), curves_request.configuration)
        except (OreReportRequestError, UnsupportedCurvesReport, ET.ParseError) as exc:
            curve_request_error = str(exc)
    roles = resolve_market_roles(root, paths["marketConfigFile"])
    required_currencies, required_indexes, required_pairs, kinds = _requirements(paths["portfolioFile"])
    sources = (paths["curveConfigFile"], paths["conventionsFile"], paths["marketDataFile"], asof)
    cross = build_exposure_usd_in_eur_closure(ExposureUsdInEurSources(*sources))
    usd = build_exposure_usd_closure(ExposureUsdSources(*sources))
    if cross.source_sha256 != usd.source_sha256:
        raise ExposureMarketAssemblyError("Exposure curve sources differ")
    available = {
        "Yield/EUR/EUR1D": cross.eur1d,
        "Yield/EUR/EUR3M": cross.eur3m,
        "Yield/USD/USD1D": usd.usd1d,
        "Yield/USD/USD3M": cross.usd3m,
        "Yield/USD/USD-IN-EUR": cross.usd_in_eur,
    }
    quote_key_digests = {"USD-IN-EUR": cross.quote_key_sha256,
                         "USD1D/USD3M": usd.quote_key_sha256}
    usd6m_projection_closure = None
    usd6m_reference = "Yield/USD/USD6M"
    usd6m_selected = any(
        role.objects["IndexForwardingCurves"].values.get(index) == usd6m_reference
        for role in roles.values() for index in required_indexes
    )
    if include_simulation_index_curves:
        # The configured LGM run needs the full resolved simulation market,
        # not only indices in this portfolio. Reuse the existing bounded
        # source recipe when the selected configuration requires it.
        usd6m_selected = usd6m_selected or usd6m_reference in (
            roles["simulation"].objects["IndexForwardingCurves"].values.values())
    if usd6m_selected:
        if (type(usd.usd3m) is not type(cross.usd3m)
                or tuple(usd.usd3m.nodes()) != tuple(cross.usd3m.nodes())):
            raise ExposureMarketAssemblyError(
                "USD3M dependency differs between selected USD curve closures")
        usd6m_projection_closure = build_exposure_usd6m_closure(
            ExposureUsdSources(*sources), base=usd, usd3m=cross.usd3m)
        source_hashes = dict(usd6m_projection_closure.source_sha256)
        expected_hashes = dict(usd.source_sha256)
        if source_hashes != expected_hashes:
            raise ExposureMarketAssemblyError("USD6M and selected USD curve sources differ")
        if (usd6m_projection_closure.usd1d is not usd.usd1d
                or usd6m_projection_closure.usd3m is not cross.usd3m):
            raise ExposureMarketAssemblyError(
                "USD6M recipe did not retain its selected USD1D and USD3M dependencies")
        available[usd6m_reference] = usd6m_projection_closure.usd6m
        quote_key_digests["USD6M"] = usd6m_projection_closure.quote_key_sha256
    if "EUR-EURIBOR-6M" in required_indexes:
        eur6m = build_exposure_eur6m_closure(
            *sources[:3], paths["marketConfigFile"], asof, roles["pricing"])
        source_hashes = dict(eur6m.source_sha256)
        cross_hashes = dict(cross.source_sha256)
        for name, key in (("curveConfigFile", "curveconfig"),
                          ("conventionsFile", "conventions"),
                          ("marketDataFile", "market")):
            if source_hashes[name] != cross_hashes[key]:
                raise ExposureMarketAssemblyError(f"EUR6M and cross-currency {key} sources differ")
        available["Yield/EUR/EUR6M"] = eur6m.eur6m
        quote_key_digests["EUR6M"] = sha256("\n".join(eur6m.quote_ids).encode()).hexdigest()
    spots = {"FX/EUR/USD": cross.spot_eur_usd}
    volatilities = {}
    if case == "capfloor" or "FxOption" in kinds:
        fx_vol = build_exposure_eurusd_fx_vol(ExposureFxVolSources(
            entrypoint, paths["curveConfigFile"], paths["marketConfigFile"],
            paths["marketDataFile"]))
        if fx_vol.spot_quote_id != "FX/RATE/EUR/USD" or fx_vol.spot != cross.spot_eur_usd:
            raise ExposureMarketAssemblyError("FX volatility and curve spot sources differ")
        volatilities["FXVolatility/EUR/USD/EURUSD"] = fx_vol
    cubic_optionlets = None
    if case == "capfloor":
        capfloor_case = capfloor_case or read_raw_usd_capfloor_case(entrypoint)
        expected_case_paths = (
            entrypoint, paths["portfolioFile"], paths["curveConfigFile"],
            paths["marketConfigFile"], paths["marketDataFile"],
            paths["pricingEnginesFile"],
        )
        if tuple(capfloor_case.source_paths) != expected_case_paths:
            raise ExposureMarketAssemblyError("CapFloor contract files differ from resolved source files")
        try:
            assert_raw_capfloor_sources_unchanged(capfloor_case)
        except ValueError as exc:
            raise ExposureMarketAssemblyError(str(exc)) from exc
        expected_case_hashes = (
            digests["oreXml"], digests["portfolioFile"], digests["curveConfigFile"],
            digests["marketConfigFile"], digests["marketDataFile"],
            digests["pricingEnginesFile"],
        )
        if capfloor_case.source_sha256 != expected_case_hashes:
            raise ExposureMarketAssemblyError("CapFloor contract digests differ from resolved source files")
        cubic_optionlets = build_raw_usd_cubic_optionlets(
            capfloor_case, usd, paths["conventionsFile"])
    role_markets = {}
    for role_name, selected in roles.items():
        bound_discount = {}
        bound_index = {}
        bound_spot = {}
        bound_vol = {}
        missing = []
        for currency in sorted(required_currencies):
            ref = selected.objects["DiscountingCurves"].values.get(currency)
            if ref is None or ref not in available:
                missing.append(f"{role_name}:DiscountingCurves:{currency}:{ref or 'unmapped'}")
            else:
                bound_discount[currency] = available[ref]
        for index in sorted(required_indexes):
            ref = selected.objects["IndexForwardingCurves"].values.get(index)
            if ref is None or ref not in available:
                missing.append(f"{role_name}:IndexForwardingCurves:{index}:{ref or 'unmapped'}")
            else:
                bound_index[index] = available[ref]
        for pair in sorted(required_pairs):
            ref = selected.objects["FxSpots"].values.get(pair)
            if ref is None or ref not in spots:
                missing.append(f"{role_name}:FxSpots:{pair}:{ref or 'unmapped'}")
            else:
                bound_spot[pair] = spots[ref]
            vol_ref = selected.objects["FxVolatilities"].values.get(pair)
            if vol_ref in volatilities:
                bound_vol[pair] = volatilities[vol_ref]
        if role_name == "pricing":
            if "FxOption" in kinds:
                for pair in sorted(required_pairs):
                    ref = selected.objects["FxVolatilities"].values.get(pair)
                    if pair not in bound_vol:
                        missing.append(f"pricing:FxVolatilities:{pair}:{ref or 'unmapped'}")
            if "CapFloor" in kinds:
                for currency in sorted(required_currencies):
                    ref = selected.objects["CapFloorVolatilities"].values.get(currency)
                    missing.append(f"pricing:CapFloorVolatilities:{currency}:{ref or 'unmapped'}")
            if "Swaption" in kinds or "CallableSwap" in kinds:
                for currency in sorted(required_currencies):
                    ref = selected.objects["SwaptionVolatilities"].values.get(currency)
                    missing.append(f"pricing:SwaptionVolatilities:{currency}:{ref or 'unmapped'}")
                missing.append("pricing:Swaption/CallableSwap model and exercise engine:unavailable")
        role_markets[role_name] = ExposureRoleMarket(selected, bound_discount, bound_index,
                                                    bound_spot, bound_vol, tuple(missing))
    ccs_calibration_market = None
    if case == "ccs":
        ccs_calibration_market = build_exposure_ccs_calibration_market(
            simulation_file=simulation_source.path,
            curve_config_file=paths["curveConfigFile"],
            conventions_file=paths["conventionsFile"],
            market_config_file=paths["marketConfigFile"],
            market_data_file=paths["marketDataFile"], asof=asof,
            fixing_data_file=paths["fixingDataFile"],
            market_roles=roles, existing_curves=available,
        )
    blockers = _curves_report_blockers(
        curves_request, curve_columns, curve_request_error, available)
    assembly = ExposureMarketAssembly(
        entrypoint=entrypoint, asof=asof, source_files=source_files,
        report_request=report_request, curves_request=curves_request,
        curve_columns=curve_columns, curve_request_error=curve_request_error,
        simulation_source=simulation_source, roles=role_markets,
        available_curves=available, available_fx_spots=spots,
        available_fx_volatilities=volatilities,
        source_sha256=digests, curve_quote_key_sha256=quote_key_digests,
        product_types=tuple(sorted(kinds)), curve_report_blockers=blockers,
        cubic_optionlet_diagnostic=cubic_optionlets,
        usd6m_projection_closure=usd6m_projection_closure,
        ccs_calibration_market=ccs_calibration_market)
    assembly.assert_sources_unchanged()
    return assembly


__all__ = ["assemble_exposure_market"]


def main(argv: list[str] | None = None) -> int:
    """Print source-bound market diagnostics without invoking ORE analytics."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect pinned Exposure market dependencies")
    parser.add_argument("ore_xml", type=Path)
    args = parser.parse_args(argv)
    assembly = assemble_exposure_market(args.ore_xml)
    print(json.dumps({
        "entrypoint": str(assembly.entrypoint),
        "asof": assembly.asof.isoformat(),
        "product_types": assembly.product_types,
        "source_sha256": dict(assembly.source_sha256),
        "curve_quote_key_sha256": dict(assembly.curve_quote_key_sha256),
        "curve_report_blockers": assembly.curve_report_blockers,
        "ccs_calibration_market": ccs_calibration_market_summary(
            assembly.ccs_calibration_market),
        "cubic_optionlet_diagnostic": None if assembly.cubic_optionlet_diagnostic is None else {
            "source": assembly.cubic_optionlet_diagnostic.source,
            "fixing_count": len(assembly.cubic_optionlet_diagnostic.fixing_dates),
            "max_abs_unit_pv_residual": assembly.cubic_optionlet_diagnostic.max_abs_unit_pv_residual,
        },
        "roles": {name: {
            "requested_selector": role.selector.requested_configuration,
            "selected_configuration": role.selector.selected_configuration,
            "discount_curves": {key: role.selector.objects["DiscountingCurves"].values[key]
                                for key in role.discount_curves},
            "index_curves": {key: role.selector.objects["IndexForwardingCurves"].values[key]
                             for key in role.index_curves},
            "fx_spots": dict(role.fx_spots),
            "fx_volatilities": {pair: {
                "source": "pinned_Exposure_EURUSD_ATM_BlackVarianceCurve",
                "curve_id": vol.curve_id,
                "pillar_count": len(vol.pillars),
                "max_quote_residual": max(abs(p.residual) for p in vol.pillars),
            } for pair, vol in role.fx_volatilities.items()},
            "missing": role.missing,
        } for name, role in assembly.roles.items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
