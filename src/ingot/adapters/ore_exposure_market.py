"""Source-selected market assembly for supported Exposure products.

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
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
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
from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolSources, build_exposure_fx_vol, ExposureFxVolSourceError,
)
from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    build_exposure_ccs_calibration_market,
)
from ingot.adapters.market_inputs.exposure_usd import (
    ExposureUsdSources, build_exposure_usd_closure,
)
from ingot.adapters.ore_exposure_market_ccs import ccs_calibration_market_summary
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly, ExposureRoleMarket,
)



from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements, selected_pair_key
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market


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


def _supports_legacy_usd_cubic_diagnostic(requirements, roles, curve_config: Path) -> bool:
    """Select the bounded USD diagnostic from its resolved product/market roles.

    Its source adapter models a USD LIBOR term-vol quote grid. Other cap/floor
    contracts use the ordinary selected dependency closure and must not cause
    this unrelated USD curve bootstrap.
    """
    if (requirements.kinds != {"CapFloor"}
            or requirements.currencies != {"USD"}
            or requirements.indexes != {"USD-LIBOR-3M"}):
        return False
    mapping = roles["pricing"].objects["CapFloorVolatilities"].values
    reference = mapping.get("USD", "")
    parts = reference.split("/")
    if len(parts) != 3 or parts[:2] != ["CapFloorVolatility", "USD"]:
        return False
    root = ET.parse(curve_config).getroot()
    nodes = [node for node in root.findall("./CapFloorVolatilities/CapFloorVolatility")
             if (node.findtext("CurveId") or "").strip() == parts[2]]
    if len(nodes) != 1:
        return False
    node = nodes[0]
    selected_index = (node.findtext("IborIndex") or node.findtext("Index") or "").strip()
    return (selected_index == "USD-LIBOR-3M"
            and (node.findtext("VolatilityType") or "").strip() == "Normal"
            and (node.findtext("InputType") or "TermVolatilities").strip() == "TermVolatilities")


def assemble_exposure_market(
    ore_xml: Path, *, capfloor_case: RawUsdCapFloorCase | None = None,
    include_simulation_index_curves: bool = False,
    include_ccs_calibration_market: bool = True,
) -> ExposureMarketAssembly:
    """Build supported source curves, then bind required objects per ORE role.

    Missing objects are returned as diagnostics. This function does not price,
    simulate, activate analytics or write any ORE report. The common marginal
    scenario builder explicitly defers the legacy full CCS calibration closure,
    so calibration uses its single source-selected rates/FX projection instead.
    """
    entrypoint = Path(ore_xml).resolve()
    ore_bytes = entrypoint.read_bytes()
    ore_digest = sha256(ore_bytes).hexdigest()
    root = ET.fromstring(ore_bytes)
    if root.tag != "ORE":
        raise ExposureMarketAssemblyError("ORE root is required")
    setup = root.find("Setup")
    if setup is None:
        raise ExposureMarketAssemblyError("ORE Setup is required")
    if not _use_at_par_coupons_curves(setup):
        raise ExposureMarketAssemblyError(
            "composite Exposure calibration does not represent useAtParCouponsCurves=N; "
            "indexed-coupon mode is supported by the standard term helper curve API only"
        )
    try:
        report_request = read_ore_report_request(root)
        asof, source_files, simulation_source = resolve_exposure_source_files(
            entrypoint, root, report_request)
    except ExposureMarketAssemblyError:
        raise
    except (ExposureSourceError, OreReportRequestError) as exc:
        raise ExposureMarketAssemblyError(str(exc)) from exc
    paths = {name: path for name, path in source_files.items() if name != "simulationFile"}
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    digests["oreXml"] = ore_digest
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
    base = report_request.base_currency
    if base is None:
        raise ExposureMarketAssemblyError("source NPV report requires an explicit base currency")
    requirements = portfolio_market_requirements(paths["portfolioFile"], base)
    required_currencies, required_indexes, required_pairs, kinds = (
        requirements.currencies, requirements.indexes, requirements.pairs, requirements.kinds)
    if kinds != {"CapFloor"} and capfloor_case is not None:
        raise ExposureMarketAssemblyError("a CapFloor contract was supplied for another portfolio")
    selected_market = build_selected_exposure_market(
        source_files, asof, roles, requirements, curve_columns,
        include_simulation_index_curves=include_simulation_index_curves)
    available = dict(selected_market.curves)
    quote_key_digests = dict(selected_market.curve_quote_hashes)
    spots = {ref: spot.value for ref, spot in selected_market.spots.items()}
    volatilities = {}
    vol_pairs = (required_pairs if "CapFloor" in kinds else requirements.option_pairs)
    if vol_pairs:
        vol_sources = ExposureFxVolSources(entrypoint, paths["curveConfigFile"],
                                           paths["marketConfigFile"], paths["marketDataFile"])
        for role_name, role in roles.items():
            for pair in vol_pairs:
                mapping = role.objects["FxVolatilities"].values
                key = selected_pair_key(mapping, pair)
                if key is None or mapping[key] in volatilities:
                    continue
                fx_vol = build_exposure_fx_vol(
                    vol_sources, key, role_name=role_name, curve_objects=available)
                spot_key = selected_pair_key(role.objects["FxSpots"].values, key)
                if spot_key is None or spots.get(role.objects["FxSpots"].values[spot_key]) != fx_vol.spot:
                    raise ExposureMarketAssemblyError("FX volatility and configured spot sources differ")
                volatilities[mapping[key]] = fx_vol
    cubic_optionlets = None
    if kinds == {"CapFloor"}:
        if capfloor_case is None and _supports_legacy_usd_cubic_diagnostic(
                requirements, roles, paths["curveConfigFile"]):
            capfloor_case = read_raw_usd_capfloor_case(entrypoint)
    if capfloor_case is not None:
        if kinds != {"CapFloor"}:
            raise ExposureMarketAssemblyError("a CapFloor contract was supplied for another portfolio")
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
        source_usd = build_exposure_usd_closure(ExposureUsdSources(
            paths["curveConfigFile"], paths["conventionsFile"],
            paths["marketDataFile"], asof))
        cubic_optionlets = build_raw_usd_cubic_optionlets(
            capfloor_case, source_usd, paths["conventionsFile"])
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
            mapping = selected.objects["FxSpots"].values
            key = selected_pair_key(mapping, pair)
            ref = mapping.get(key) if key else None
            if ref is None or ref not in spots:
                missing.append(f"{role_name}:FxSpots:{pair}:{ref or 'unmapped'}")
            else:
                bound_spot[key] = spots[ref]
            mapping = selected.objects["FxVolatilities"].values
            vol_key = selected_pair_key(mapping, pair)
            vol_ref = mapping.get(vol_key) if vol_key else None
            if vol_ref in volatilities:
                bound_vol[vol_key] = volatilities[vol_ref]
        if role_name == "pricing":
            if "FxOption" in kinds:
                for pair in sorted(requirements.option_pairs):
                    mapping = selected.objects["FxVolatilities"].values
                    key = selected_pair_key(mapping, pair)
                    ref = mapping.get(key) if key else None
                    if key not in bound_vol:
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
    if requirements.cross_currency_swap and include_ccs_calibration_market:
        ccs_calibration_market = build_exposure_ccs_calibration_market(
            simulation_file=simulation_source.path,
            curve_config_file=paths["curveConfigFile"],
            conventions_file=paths["conventionsFile"],
            market_config_file=paths["marketConfigFile"],
            market_data_file=paths["marketDataFile"], asof=asof,
            fixing_data_file=paths["fixingDataFile"],
            market_roles=roles, existing_curves=available,
            existing_curve_evidence=selected_market.curve_quote_evidence,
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
        curve_quote_evidence=selected_market.curve_quote_evidence,
        cubic_optionlet_diagnostic=cubic_optionlets,
        ccs_calibration_market=ccs_calibration_market)
    assembly.assert_sources_unchanged()
    return assembly


__all__ = ["assemble_exposure_market"]


def main(argv: list[str] | None = None) -> int:
    """Print source-bound market diagnostics without invoking ORE analytics."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect configured Exposure market dependencies")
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
                "source": "source_configured_ATM_BlackVarianceCurve",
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
