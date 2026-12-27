"""Scoped XVA using ORE's saved native trade and scenario cubes."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_cli_output_path import report_output_directory
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_setup_overrides import reject_unowned_output_format
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit,
    source_netting_contract,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.ore_request import xva_exposure_profile_flags
from ingot.errors import UnsupportedInputError
from ingot.adapters.report_inputs.exposure_ccs_saved_collateral import saved_ccs_collateral_inputs
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import build_active_csa_mpor_netting_result
from ingot.collateral.active_adjustments import active_collateral_increments
from ingot.reports.active_csa_side import render_active_csa_side_reports
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, aggregate_exposures,
)
from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data, read_ore_npv_cube,
)
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.ore_cube import stream_ore_cube_reports, stream_ore_net_cube_with_collateral
from ingot.reports.publication import report_filename
from ingot.scenario_identity import ScenarioIdentity

CAPABILITY = "exposure_ccs_saved_xva"
_SETUP = {
    "asofDate", "inputPath", "outputPath", "logFile", "logMask",
    "marketDataFile", "fixingDataFile", "implyTodaysFixings", "curveConfigFile",
    "conventionsFile", "marketConfigFile", "pricingEnginesFile", "portfolioFile",
    "observationModel", "continueOnError", "calendarAdjustment",
    "currencyConfiguration", "includeTodaysCashFlows", "baseCurrency",
}
_XVA = {
    "active", "useXvaRunner", "csaFile", "cubeFile", "scenarioFile", "baseCurrency",
    "exposureProfiles", "exposureProfilesByTrade", "cva", "dva", "dvaName",
    "quantile", "rawCubeOutputFile", "netCubeOutputFile", "calculationType", "MporMode",
    "mporCashFlowMode",
}
_SIM = {
    "active", "simulationConfigFile", "pricingEnginesFile", "baseCurrency",
    "observationModel", "cubeFile", "aggregationScenarioDataFileName", "storeFlows",
}
_SIZE_LIMIT = 32 * 1024 * 1024


def _file_name(name: str) -> str:
    if not report_filename(name) or Path(name).name != name:
        raise UnsupportedInputError("CCS XVA cube and report names must be local filenames")
    return name


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _SIZE_LIMIT:
        raise UnsupportedInputError("CCS XVA input cubes must be regular bounded files")
    return sha256(path.read_bytes()).hexdigest()


def _bind_cubes(output: Path, params, assembly, book, *, store_flows: bool):
    cube_path = output / _file_name(params["cubeFile"])
    scenario_path = output / _file_name(params["scenarioFile"])
    if cube_path.name.casefold() == scenario_path.name.casefold():
        raise UnsupportedInputError("CCS XVA requires distinct trade and scenario cubes")
    digests = tuple(_digest(p) for p in (cube_path, scenario_path))
    marks = read_ore_npv_cube(cube_path)
    scenarios = read_ore_aggregation_scenario_data(scenario_path)
    numeraires = dict((key, ix) for ix, key in enumerate(scenarios.keys)).get((2, ""))
    configured = ET.parse(assembly.simulation_source.path).getroot()
    stored = ET.fromstring(marks.scenario_generator_xml) if marks.scenario_generator_xml else None
    if stored is None or any(
            not configured.findtext(f"./Parameters/{field}")
            or configured.findtext(f"./Parameters/{field}") != stored.findtext(f"./Parameters/{field}")
            for field in ("Grid", "Samples", "Seed", "Sequence")
    ) or stored.findtext("./Parameters/MporMode") != "ActualDate":
        raise UnsupportedInputError("saved CCS cube generator differs from selected simulation configuration")
    if (marks.asof != assembly.asof or set(marks.ids) != set(book.trade_ids)
            or marks.depth != (3 if store_flows else 1) or marks.uses_double_precision
            or bool(marks.store_flows) != store_flows
            or any(node.findtext("./Parameters/CloseOutLag") not in (None, "", "0D", "0W")
                   for node in (configured, stored))
            or marks.store_credit_state_npvs not in (None, 0)
            or (len(marks.dates), marks.samples) != (scenarios.dim_dates, scenarios.dim_samples)
            or int(configured.findtext("./Parameters/Samples")) != marks.samples
            or numeraires is None or np.any(scenarios.values[:, :, numeraires] <= 0)):
        raise UnsupportedInputError("saved CCS cube axes or stored-default-PV layout are incompatible")
    paths = tuple(range(marks.samples))
    dates = (marks.asof, *marks.dates)
    currency = params['baseCurrency']
    if configured.findtext('./CrossAssetModel/DomesticCcy') != currency:
        raise UnsupportedInputError('saved CCS XVA reporting currency must match the model numeraire')
    clock = stored.findtext("./Parameters/DayCounter")
    if clock != "Actual/Actual (ISDA)":
        raise UnsupportedInputError("saved CCS XVA requires the native Actual/Actual (ISDA) clock")
    identity = ScenarioIdentity(":".join(digests), currency, currency, "LGM", marks.asof, clock, paths)
    # Native single-precision reports read the separate t0 field at float32
    # precision and replicate it on the path axis. Future marks already carry
    # numeraire deflation; do not deflate again or regenerate any paths.
    values = np.empty((len(marks.ids), marks.samples, len(dates)), dtype=np.float32)
    values[:, :, 0] = marks.t0_values[:, None]
    values[:, :, 1:] = marks.values[:, :, :, 0].transpose(0, 2, 1)
    cube = DiscountedMarkCube(marks.ids, dates, values, currency, identity.day_counter, paths, identity)
    flows = marks.values[:, :, :, 1:].transpose(0, 2, 1, 3) if store_flows else None
    if flows is not None and (np.any(flows[..., 0] < 0) or np.any(flows[..., 1] > 0)):
        raise UnsupportedInputError("saved MPOR positive or negative cashflow depths have the wrong sign")
    return cube, scenarios, flows, (cube_path, scenario_path), digests


def _gap_cashflows(flows, mode):
    if mode == "BothPay":
        return None
    if flows is None:
        raise UnsupportedInputError("MPOR payment modes require a saved positive and negative flow cube")
    # ORE nets each stored flow direction independently, then applies the
    # payment policy. Amounts are already deflated in the source transport.
    net = np.sum(flows, axis=0, dtype=float)
    if mode == "WePay":
        return net[..., 0].T
    if mode == "TheyPay":
        return net[..., 1].T
    return (net[..., 0] + net[..., 1]).T


def _reports(assembly, contract, cube, scenarios, scenario_sha256, params, flows, gap):
    book = contract.book
    assignments = NettingAssignments(cube.trade_ids, tuple(book.bindings[t][1] for t in cube.trade_ids))
    quantile = float(params.get("quantile", "0.95"))
    net = aggregate_exposures(cube, assignments, quantile=quantile)
    trade = aggregate_exposures(cube, NettingAssignments(cube.trade_ids, cube.trade_ids), quantile=quantile)
    own = params.get("dvaName")
    names = set(contract.counterparty_by_netting_set.values())
    if own:
        names.add(own)
    dates = cube.dates
    s, rr, refs, provenance = build_selected_ccs_credit(
        assembly, tuple(sorted(names)), dates, market_role="simulation")
    credit = {
        name: CreditInputs(dates, s[refs[cp]], s[refs[own]] if own else (1.0,) * len(dates),
                           rr[refs[cp]], rr[refs[own]] if own else 0.0, cube.clock_id, provenance)
        for name, cp in contract.counterparty_by_netting_set.items()
    }
    discount = assembly.roles["pricing"]
    currency = cube.currency
    ref = discount.selector.objects["DiscountingCurves"].values.get(currency)
    sim_ref = assembly.roles["simulation"].selector.objects["DiscountingCurves"].values.get(currency)
    curve = discount.discount_curves.get(currency)
    if not ref or ref != sim_ref or curve is None:
        raise UnsupportedInputError("CCS XVA requires one shared EUR discount role")
    dfs = tuple(float(curve.discount(ql.Date(d.day, d.month, d.year),
                                     bool(curve.allowsExtrapolation()))) for d in dates)
    maturities = book.maturities
    net_maturities = {
        label: max(maturities[t] for t, c in zip(assignments.trade_ids, assignments.netting_sets, strict=True)
                   if c == label) for label in net
    }
    active, collateral, side_reports = {}, {}, {}
    for label, terms in contract.active_terms.items():
        ledger, numeraires = saved_ccs_collateral_inputs(assembly, cube, scenarios, terms, scenario_sha256)
        exposure = build_active_csa_mpor_netting_result(
            cube, assignments, terms, ledger, credit[label], maturity=net_maturities[label],
            quantile=quantile, calculation_type=params["calculationType"], gap_cashflows=gap,
        ).exposure
        active[label] = exposure
        net[label] = exposure.profiles
        increments = active_collateral_increments(exposure, terms, ledger, numeraires)
        collateral[label], companion = render_active_csa_side_reports(
            label, dates, exposure.expected_collateral[1:], *increments)
        side_reports.update(companion)
    adjustments = ("CVA", *(("DVA",) if own else ()), *(("COLVA", "CollateralFloor") if active else ()))
    inputs = NativeInactiveCsaXvaReportInputs(
        discounted_cube=cube, assignments=assignments, profiles_by_netting_set=net,
        profiles_by_trade=trade, netting_maturities=net_maturities, trade_maturities=maturities,
        discount_factors=dfs, discount_reference=ref, credit_by_netting_set=credit,
        active_adjustments=adjustments, active_exposure_by_netting_set=active,
        expected_collateral_by_netting_set={key: exp.expected_collateral for key, exp in active.items()},
        computed_adjustments_by_netting_set=collateral,
    )
    net_profiles, trade_profiles = xva_exposure_profile_flags(params)
    reports = dict(render_native_inactive_csa_xva_reports(
        inputs, netting_profiles=net_profiles, trade_profiles=trade_profiles))
    if net_profiles:
        reports.update(side_reports)
    raw, netted = stream_ore_cube_reports(
        cube, assignments, native_ties=True, canonical_display_zero=True, future_cashflow_depths=flows)
    if active and params.get("netCubeOutputFile"):
        netted = stream_ore_net_cube_with_collateral(cube, assignments, active, native_ties=True)
    for param, report in (("rawCubeOutputFile", raw), ("netCubeOutputFile", netted)):
        if params.get(param):
            name = _file_name(params[param])
            if name.casefold() in {n.casefold() for n in reports}:
                raise UnsupportedInputError("CCS XVA report filenames collide")
            reports[name] = report
    return reports


def build_saved_ccs_xva_bundle(source: Path, bundle_factory):
    original = source.read_bytes()
    root = ET.fromstring(original)
    reject_unowned_output_format(root, CAPABILITY)
    request = read_ore_report_request(root)
    active = request.active_by_name
    simulation = request.by_name.get("simulation")
    if set(active) != {"xva"} or simulation is None or simulation.active:
        raise UnsupportedInputError("CCS cube replay requires only XVA and inactive simulation configuration")
    p = active["xva"].parameters
    if (set(request.setup_parameters) - _SETUP or set(p) - _XVA or set(simulation.parameters) - _SIM
            or p.get("useXvaRunner", "N") != "N" or p.get("baseCurrency") != "EUR"
            or request.setup_parameters.get("baseCurrency", "EUR") != "EUR"
            or simulation.parameter("baseCurrency", "EUR") != "EUR"
            or request.setup_parameters.get("includeTodaysCashFlows", "N") != "N"
            or not p.get("cubeFile") or not p.get("scenarioFile")
            or (p.get("dva", "N") == "Y") != bool(p.get("dvaName"))):
        raise UnsupportedInputError("unsupported scoped CCS saved-cube controls")
    flow_flag = simulation.parameter("storeFlows", "N")
    mode = p.get("mporCashFlowMode", "BothPay")
    if flow_flag not in {"Y", "N"} or mode not in {"BothPay", "NonePay", "WePay", "TheyPay"}:
        raise UnsupportedInputError("unsupported saved CCS MPOR flow storage or payment mode")
    assembly = assemble_exposure_market(
        source, include_ccs_calibration_market=False, saved_cube_consumer=True)
    contract = source_netting_contract(assembly, saved_cube_consumer=True)
    if contract.active_terms:
        terms, *other = contract.active_terms.values()
        if (other or len(contract.counterparty_by_netting_set) != 1 or terms.currency != p["baseCurrency"]
                or terms.call_frequency != "1D" or terms.post_frequency != "1D"
                or terms.margin_period_days != 14 or p.get("calculationType") != "Symmetric"
                or p.get("MporMode", "ActualDate") != "ActualDate"
                or any((terms.threshold_pay, terms.threshold_receive, terms.minimum_transfer_amount_pay,
                        terms.minimum_transfer_amount_receive, terms.independent_amount_held,
                        terms.remuneration_spread_pay, terms.remuneration_spread_receive))):
            raise UnsupportedInputError("active CSA is not supported outside single daily two-week Symmetric cash settlement")
    elif flow_flag == "Y" or {"calculationType", "MporMode", "mporCashFlowMode"} & p.keys():
        raise UnsupportedInputError("saved CCS collateral controls require an active agreement")
    output = report_output_directory(source, root=root)
    cube, scenarios, flows, input_paths, digests = _bind_cubes(
        output, p, assembly, contract.book, store_flows=flow_flag == "Y")
    reports = _reports(assembly, contract, cube, scenarios, digests[1], p,
                       flows, _gap_cashflows(flows, mode))
    input_names = tuple(path.name for path in input_paths)
    if set(map(str.casefold, input_names)) & set(map(str.casefold, reports)):
        raise UnsupportedInputError("CCS XVA cannot publish over an input cube")
    assembly.assert_sources_unchanged()
    if (tuple(_digest(path) for path in input_paths) != digests
            or sha256(contract.path.read_bytes()).hexdigest() != contract.sha256):
        raise UnsupportedInputError("CCS XVA inputs changed during aggregation")
    return bundle_factory(
        CAPABILITY, source, ("xva",), reports, False,
        ("active daily same-currency cash CSA; " if contract.active_terms else "inactive CSA; ")
        + "CCS XVA from saved native cubes; no simulated paths",
        ({"name": "xva", "analytic": "xva", "requested": True, "status": "COMPLETE",
          "output_files": tuple(reports), "row_count": None, "blockers": (),
          "input_sha256": {path.name: digest for path, digest in zip(input_paths, digests, strict=True)}},
         {"name": "xva_supplemental_native_reports", "analytic": "xva", "requested": True,
          "status": "DEFERRED", "output_files": (), "row_count": None,
          "blockers": ("native supplemental reports and scenario-cube re-export are not implemented",)}),
        protected_input_names=input_names)
