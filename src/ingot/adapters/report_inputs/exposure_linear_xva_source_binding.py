"""Resolve source XML trade, netting and active-CSA bindings for linear XVA."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_run_paths import assembly_run_paths
from ingot.adapters.ore_netting_identity import ore_netting_id
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio,
)
from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    read_linear_xva_source_controls, requested_linear_adjustments,
)
from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
from ingot.adapters.report_inputs.exposure_xva_credit_roles import require_sensitivity_credit_mappings
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError

def _source_binding(source: ExposureLinearCalibratedRun, *, allow_sensitivity_base: bool = False,
                    allow_one_sided_funding: bool = False):
    assembly = source.assembly
    market = source.calibrated_run.pricing_market
    controls=read_linear_xva_source_controls(
        assembly.entrypoint, allow_sensitivity_base=allow_sensitivity_base,
        allow_one_sided_funding=allow_one_sided_funding, paths=getattr(assembly, "run_paths", None))
    params=controls.params
    if params["baseCurrency"]!=market.measure_currency:
        raise UnsupportedInputError("source static credit base differs from calibrated measure")
    path,csa=controls.csa_path,controls.csa_active_flags
    portfolio = ET.fromstring(assembly.source_files["portfolioFile"].read_bytes())
    option_maturities = {}
    if "FxOption" in assembly.product_types:
        files = assembly.source_files
        paths = assembly_run_paths(assembly)
        option_request = RunRequest(
            ValuationContext(assembly.asof, market.measure_currency), (),
            paths.input_dir, paths.output_dir,
            files["marketDataFile"], files["fixingDataFile"], files["curveConfigFile"],
            files["conventionsFile"], files["marketConfigFile"],
            assembly.roles["pricing"].selector.selected_configuration, {},
            ore_file=assembly.entrypoint, source_files=files,
        )
        try:
            options, _ = _source_fx_options(option_request)
        except ExposureFxAdditionalResultsError as exc:
            raise UnsupportedInputError(str(exc)) from exc
        option_maturities = {option.trade_id: option.maturity for option in options}
    bindings = {}
    expired = []
    asof = assembly.asof
    for trade in portfolio.findall("./Trade"):
        key = trade.get("id")
        cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
        envelope = trade.find("./Envelope")
        net = ore_netting_id(envelope, required=False) if envelope is not None else ""
        if not key or not cp or not net or key in bindings or csa.get(net) not in {"false", "true"}:
            raise UnsupportedInputError("source static credit requires unique configured CSA trade binding")
        bindings[key] = (net, cp)
        # Keep an option live through its unresolved premium cashflow, using
        # the shared parsed contract's effective maturity rather than expiry.
        kind = (trade.findtext("./TradeType") or "").strip().casefold()
        if kind == "fxforward":
            maturity = date.fromisoformat(trade.findtext("./FxForwardData/ValueDate"))
        elif kind == "fxoption":
            maturity = option_maturities.get(key)
        else:
            maturity = None
        if maturity is not None and maturity <= asof:
            expired.append(key)
    cp_by_net = {}
    for net, cp in bindings.values():
        if cp_by_net.setdefault(net, cp) != cp:
            raise UnsupportedInputError("one static credit netting set cannot mix counterparties")
    if allow_sensitivity_base or "xvaSensitivity" in assembly.report_request.active_by_name:
        own = params.get("dvaName", "")
        obligors = {*cp_by_net.values(), *([own] if own else [])}
        require_sensitivity_credit_mappings(assembly, obligors, market_roles=("pricing", "simulation"))
    closeout_grid = source.calibrated_run.generated_paths.closeout_grid
    if controls.double_precision_cubes:
        simulation = ET.parse(assembly.source_files["simulationFile"]).getroot()
        if (simulation.findtext("./Parameters/storeFlows", "N").strip().upper() != "N"
                or simulation.findtext("./Parameters/storeCreditStateNPVs", "0").strip() != "0"):
            raise UnsupportedInputError(
                "useDoublePrecisionCubes does not support stored flows or credit-state marks")
    if controls.double_precision_cubes and (
            any(csa[net] == "true" for net in cp_by_net) or closeout_grid is not None
            or not partition_exposure_portfolio(assembly).kinds <= {
                ExposureTradeKind.FIXED_SWAP, ExposureTradeKind.TERM_SWAP,
                ExposureTradeKind.OVERNIGHT_SWAP, ExposureTradeKind.FX_FORWARD}):
        raise UnsupportedInputError(
            "useDoublePrecisionCubes supports local fixed/term/overnight swaps and FX forwards "
            "with inactive CSA and no paired closeout only")
    active_terms = select_linear_active_terms(
        assembly, controls, cp_by_net, closeout_grid=closeout_grid,
        inactive_sensitivity_base=(allow_sensitivity_base and params.get("active") == "N"),
    )
    return params, bindings, tuple(expired), cp_by_net, path, controls.csa_digest, active_terms


def _resolve_xva_report_discount(
    assembly: ExposureMarketAssembly, *, base: str, params: Mapping[str, str],
    active_csa: bool, allow_sensitivity_base: bool,
) -> tuple[str, ql.YieldTermStructure]:
    """Resolve the initial-market discount used for ordinary XVA report factors."""
    references = {}
    for name in ("pricing", "simulation"):
        mapping = assembly.roles[name].selector.objects.get("DiscountingCurves")
        reference = mapping.values.get(base) if mapping is not None else None
        if not reference:
            raise UnsupportedInputError(f"selected {name} role has no {base} base discount curve")
        references[name] = reference
    if references["pricing"] != references["simulation"]:
        unsupported = []
        if active_csa:
            unsupported.append("active CSA")
        if ("FVA" in requested_linear_adjustments(params)
                or params.get("fvaBorrowingCurve") or params.get("fvaLendingCurve")):
            unsupported.append("funding")
        if allow_sensitivity_base or "xvaSensitivity" in assembly.report_request.active_by_name:
            unsupported.append("XVA sensitivity")
        if unsupported:
            raise UnsupportedInputError(
                f"split pricing/simulation {base} base discount curves "
                f"({references['pricing']} vs {references['simulation']}) are unsupported for "
                + ", ".join(unsupported))
    # Native PostProcess uses simulation; classic sensitivity uses pricing.
    name = "pricing" if allow_sensitivity_base else "simulation"
    reference = references[name]
    curve = assembly.available_curves.get(reference)
    if curve is None and assembly.ccs_calibration_market is not None:
        curve = assembly.ccs_calibration_market.curve_objects.get(reference)
    if curve is None:
        raise UnsupportedInputError(
            f"configured {name} {base} base discount curve unavailable: {reference}")
    return reference, curve
