"""Scoped XVA using ORE's saved native trade and scenario cubes."""
from __future__ import annotations

from dataclasses import dataclass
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
from ingot.adapters.report_inputs.exposure_ccs_saved_lineage import read_saved_ccs_lineage
from ingot.reports.ore_request import xva_exposure_profile_flags
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import gap_cashflows_from_signed_depths
from ingot.errors import UnsupportedInputError
from ingot.conventions.calendars import resolve_calendar
from ingot.adapters.report_inputs.exposure_ccs_saved_collateral import saved_ccs_collateral_inputs
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import build_active_csa_mpor_netting_result
from ingot.collateral.active_adjustments import active_collateral_increments
from ingot.reports.active_csa_side import render_active_csa_side_reports
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, TradeMarkCube, aggregate_exposures,
)
from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data, read_ore_npv_cube,
)
from ingot.reports.native_exposure_xva import (
    NativeInactiveCsaXvaReportInputs, render_native_inactive_csa_xva_reports,
)
from ingot.reports.ore_cube import (
    stream_ore_cube_reports, stream_ore_net_cube_with_collateral, stream_ore_paired_raw_cube,
)
from ingot.ore_definitions import parse_simulation_xml
from ingot.ore_definitions.simulation_artifacts import OreAggregationScenarioData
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


@dataclass(frozen=True, slots=True)
class SavedCcsCubeInputs:
    default: DiscountedMarkCube
    scenarios: OreAggregationScenarioData
    flows: np.ndarray | None
    raw_closeout: TradeMarkCube | None
    closeout: DiscountedMarkCube | None
    paths: tuple[Path, Path]
    digests: tuple[str, str]


def _bind_cubes(output: Path, params, assembly, book, configured, *, store_flows: bool, mpor_mode: str):
    cube_path = output / _file_name(params["cubeFile"])
    scenario_path = output / _file_name(params["scenarioFile"])
    if cube_path.name.casefold() == scenario_path.name.casefold():
        raise UnsupportedInputError("CCS XVA requires distinct trade and scenario cubes")
    digests = tuple(_digest(p) for p in (cube_path, scenario_path))
    marks = read_ore_npv_cube(cube_path)
    scenarios = read_ore_aggregation_scenario_data(scenario_path)
    numeraires = dict((key, ix) for ix, key in enumerate(scenarios.keys)).get((2, ""))
    stored = ET.fromstring(marks.scenario_generator_xml) if marks.scenario_generator_xml else None
    paired = params.get("calculationType") == "NoLag"
    if stored is None or any(
            not configured.findtext(f"./Parameters/{field}")
            or configured.findtext(f"./Parameters/{field}") != stored.findtext(f"./Parameters/{field}")
            for field in ("Grid", "Samples", "Seed", "Sequence")
    ) or stored.findtext("./Parameters/MporMode") != mpor_mode:
        raise UnsupportedInputError("saved CCS cube generator differs from selected simulation configuration")
    configured_lag = configured.findtext("./Parameters/CloseOutLag")
    stored_lag = stored.findtext("./Parameters/CloseOutLag")
    # Resolve only the grid and clock, not the original calibration model.
    grid_source = ET.Element("Simulation")
    grid_source.append(configured.find("Parameters"))
    binding = parse_simulation_xml(grid_source, valuation_date=assembly.asof).parameters
    grid = binding.date_grid if binding else None
    calendar = resolve_calendar(binding.calendar) if binding else None
    if (grid is None or calendar is None
            or calendar.name() != stored.findtext("./Parameters/Calendar")
            or binding.day_counter != stored.findtext("./Parameters/DayCounter")
            or grid.future_pillars != marks.dates):
        raise UnsupportedInputError("saved CCS trade cube dates, calendar or clock differ from selected simulation")
    if paired:
        closeout_grid = grid.close_out_grid
        if (configured_lag != "2W" or stored_lag != "2W" or closeout_grid is None
                or closeout_grid.mode != mpor_mode or binding.grid.kind != "uniform"
                or any(close <= valuation for valuation, close in closeout_grid.valuation_to_close_out)):
            raise UnsupportedInputError("saved CCS NoLag requires the bound paired two-week closeout grid")
    elif any(lag not in (None, "", "0D", "0W") for lag in (configured_lag, stored_lag)):
        raise UnsupportedInputError("saved CCS stored-default mode requires an unpaired grid")
    flow_index = 1 + int(paired)
    if (marks.asof != assembly.asof or set(marks.ids) != set(book.trade_ids)
            or marks.depth != flow_index + 2 * int(store_flows) or marks.uses_double_precision
            or bool(marks.store_flows) != store_flows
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
    raw_closeout, closeout = None, None
    if paired:
        # Pinned ORE stores native float32 depth-one raw marks, then divides
        # per trade by the same-row *default* numeraire (not closeout date).
        # Keep the ratios float64 through netting, exactly as CubeInterpretation.
        raw = np.empty_like(values, dtype=float)
        raw[:, :, 0] = values[:, :, 0]
        raw[:, :, 1:] = marks.values[:, :, :, 1].transpose(0, 2, 1)
        raw_closeout = TradeMarkCube(
            marks.ids, dates, raw, currency, identity.day_counter, paths, identity)
        deflated = raw.copy()
        deflated[:, :, 1:] /= scenarios.values[:, :, numeraires].T[None, ...]
        closeout = DiscountedMarkCube(
            marks.ids, dates, deflated, currency, identity.day_counter, paths, identity)
    flows = marks.values[:, :, :, flow_index:].transpose(0, 2, 1, 3) if store_flows else None
    if flows is not None and (np.any(flows[..., 0] < 0) or np.any(flows[..., 1] > 0)):
        raise UnsupportedInputError("saved MPOR positive or negative cashflow depths have the wrong sign")
    return SavedCcsCubeInputs(cube, scenarios, flows, raw_closeout, closeout, (cube_path, scenario_path), digests)


def _reports(assembly, contract, saved, params, gap):
    cube, scenarios, flows = saved.default, saved.scenarios, saved.flows
    scenario_sha256 = saved.digests[1]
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
            quantile=quantile, calculation_type=params["calculationType"],
            closeout_cube=saved.closeout, gap_cashflows=gap,
        ).exposure
        active[label] = exposure
        net[label] = exposure.profiles
        increments = active_collateral_increments(exposure, terms, ledger, numeraires)
        collateral[label], companion = render_active_csa_side_reports(
            label, dates, exposure.expected_collateral[1:], *increments, native_ties=saved.closeout is not None)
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
    if saved.raw_closeout is not None and params.get("rawCubeOutputFile"):
        raw = stream_ore_paired_raw_cube(
            cube, saved.raw_closeout, assignments, native_ties=True, future_cashflow_depths=flows)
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
    assembly = assemble_exposure_market(
        source, include_ccs_calibration_market=False, saved_cube_consumer=True)
    contract = source_netting_contract(assembly, saved_cube_consumer=True)
    configured = ET.parse(assembly.simulation_source.path).getroot()
    mpor_mode = configured.findtext("./Parameters/MporMode", "ActualDate")
    paired = p.get("calculationType") == "NoLag"
    mode = p.get("mporCashFlowMode", "NonePay" if mpor_mode == "StickyDate" else "BothPay")
    if (flow_flag not in {"Y", "N"} or mode not in {"BothPay", "NonePay", "WePay", "TheyPay"}
            or mpor_mode not in {"ActualDate", "StickyDate"}
            or p.get("MporMode", mpor_mode) != mpor_mode
            or (mpor_mode == "StickyDate" and (not paired or mode != "NonePay" or flow_flag != "N"))):
        raise UnsupportedInputError("unsupported saved CCS MPOR flow storage or payment mode")
    if contract.active_terms:
        terms, *other = contract.active_terms.values()
        if (other or len(contract.counterparty_by_netting_set) != 1
                or terms.call_frequency != "1D" or terms.post_frequency != "1D"
                or terms.margin_period_days != 14
                or p.get("calculationType") not in {"Symmetric", "AsymmetricCVA", "AsymmetricDVA", "NoLag"}
                or any((terms.independent_amount_held,
                        terms.remuneration_spread_pay, terms.remuneration_spread_receive))):
            raise UnsupportedInputError("active CSA is not supported outside single daily two-week cash settlement")
        if paired and (terms.currency != p["baseCurrency"] or any((
                terms.threshold_pay, terms.threshold_receive, terms.minimum_transfer_amount_pay,
                terms.minimum_transfer_amount_receive))):
            raise UnsupportedInputError(
                "paired NoLag replay requires same-currency CSA and zero thresholds and minimum transfers")
    elif flow_flag == "Y" or {"calculationType", "MporMode", "mporCashFlowMode"} & p.keys():
        raise UnsupportedInputError("saved CCS collateral controls require an active agreement")
    output = report_output_directory(source, root=root)
    saved = _bind_cubes(output, p, assembly, contract.book, configured, store_flows=flow_flag == "Y", mpor_mode=mpor_mode)
    lineage = read_saved_ccs_lineage(output, dict(zip(
        (path.name for path in saved.paths), saved.digests, strict=True)))
    gap = gap_cashflows_from_signed_depths(saved.flows, mode) if mpor_mode == "ActualDate" else None
    reports = _reports(assembly, contract, saved, p, gap)
    input_paths, digests = saved.paths, saved.digests
    input_names = tuple(path.name for path in input_paths)
    if set(map(str.casefold, input_names)) & set(map(str.casefold, reports)):
        raise UnsupportedInputError("CCS XVA cannot publish over an input cube")
    assembly.assert_sources_unchanged()
    lineage.assert_unchanged()
    if (tuple(_digest(path) for path in input_paths) != digests
            or sha256(contract.path.read_bytes()).hexdigest() != contract.sha256):
        raise UnsupportedInputError("CCS XVA inputs changed during aggregation")
    return bundle_factory(
        CAPABILITY, source, ("xva",), reports, False,
        ("active daily cash CSA; " if contract.active_terms else "inactive CSA; ")
        + (f"paired {mpor_mode}/NoLag; " if paired else "")
        + "CCS XVA from saved native cubes; no simulated paths",
        ({"name": "xva", "analytic": "xva", "requested": True, "status": "COMPLETE",
          "output_files": tuple(reports), "row_count": None, "blockers": (),
          **lineage.metadata,
          "input_sha256": {path.name: digest for path, digest in zip(input_paths, digests, strict=True)}},
         {"name": "xva_supplemental_native_reports", "analytic": "xva", "requested": True,
          "status": "DEFERRED", "output_files": (), "row_count": None,
          "blockers": ("native supplemental reports and scenario-cube re-export are not implemented",)}),
        protected_input_names=input_names)
