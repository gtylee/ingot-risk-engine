"""Scoped XVA using ORE's saved native trade and scenario cubes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
import numpy as np

from ingot.adapters.ore_cli_output_path import report_output_directory
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_setup_overrides import reject_unowned_output_format
from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import (
    CcsMporCubeInputs, bind_paired_closeout, ccs_report_filename, render_ccs_mpor_reports,
)
from ingot.adapters.report_inputs.exposure_ccs_saved_lineage import read_saved_ccs_lineage
from ingot.adapters.report_inputs.exposure_ccs_saved_policy import (
    SavedCcsReplayPolicy, resolve_saved_ccs_replay_policy,
)
from ingot.adapters.report_inputs.exposure_ccs_xva_source import source_netting_contract
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube
from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data, read_ore_npv_cube,
)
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


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _SIZE_LIMIT:
        raise UnsupportedInputError("CCS XVA input cubes must be regular bounded files")
    digest = sha256()
    received = 0
    with path.open("rb") as stream:
        while block := stream.read(min(1024 * 1024, _SIZE_LIMIT + 1 - received)):
            received += len(block)
            if received > _SIZE_LIMIT:
                raise UnsupportedInputError("CCS XVA input cubes must be regular bounded files")
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class SavedCcsCubeInputs:
    inputs: CcsMporCubeInputs
    paths: tuple[Path, Path]
    digests: tuple[str, str]


def _bind_cubes(output: Path, params, assembly, book, policy: SavedCcsReplayPolicy):
    cube_path = output / ccs_report_filename(params["cubeFile"])
    scenario_path = output / ccs_report_filename(params["scenarioFile"])
    if cube_path.name.casefold() == scenario_path.name.casefold():
        raise UnsupportedInputError("CCS XVA requires distinct trade and scenario cubes")
    digests = tuple(_digest(p) for p in (cube_path, scenario_path))
    marks = read_ore_npv_cube(cube_path)
    scenarios = read_ore_aggregation_scenario_data(scenario_path)
    numeraires = dict((key, ix) for ix, key in enumerate(scenarios.keys)).get((2, ""))
    policy.validate_cube_grid(marks.scenario_generator_xml, marks.dates)
    if (marks.asof != assembly.asof or set(marks.ids) != set(book.trade_ids)
            or marks.depth != policy.depth or marks.uses_double_precision
            or bool(marks.store_flows) != policy.store_flows
            or marks.store_credit_state_npvs not in (None, 0)
            or (len(marks.dates), marks.samples) != (scenarios.dim_dates, scenarios.dim_samples)
            or policy.simulation.samples != marks.samples
            or numeraires is None or np.any(scenarios.values[:, :, numeraires] <= 0)):
        raise UnsupportedInputError("saved CCS cube axes or stored-default-PV layout are incompatible")
    paths = tuple(range(marks.samples))
    dates = (marks.asof, *marks.dates)
    currency, clock = policy.currency, policy.simulation.day_counter
    identity = ScenarioIdentity(":".join(digests), currency, currency, "LGM", marks.asof, clock, paths)
    # Native single-precision reports read the separate t0 field at float32
    # precision and replicate it on the path axis. Future marks already carry
    # numeraire deflation; do not deflate again or regenerate any paths.
    values = np.empty((len(marks.ids), marks.samples, len(dates)), dtype=np.float32)
    values[:, :, 0] = marks.t0_values[:, None]
    values[:, :, 1:] = marks.values[:, :, :, 0].transpose(0, 2, 1)
    cube = DiscountedMarkCube(marks.ids, dates, values, currency, identity.day_counter, paths, identity)
    raw_closeout, closeout = None, None
    if policy.paired:
        # Pinned ORE stores native float32 depth-one raw marks, then divides
        # per trade by the same-row *default* numeraire (not closeout date).
        # Keep the ratios float64 through netting, exactly as CubeInterpretation.
        raw = np.empty_like(values, dtype=float)
        raw[:, :, 0] = values[:, :, 0]
        raw[:, :, 1:] = marks.values[:, :, :, 1].transpose(0, 2, 1)
        raw_closeout = TradeMarkCube(
            marks.ids, dates, raw, currency, identity.day_counter, paths, identity)
        closeout = bind_paired_closeout(cube, raw_closeout, scenarios)
    flows = marks.values[:, :, :, policy.flow_index:].transpose(0, 2, 1, 3) if policy.store_flows else None
    if flows is not None and (np.any(flows[..., 0] < 0) or np.any(flows[..., 1] > 0)):
        raise UnsupportedInputError("saved MPOR positive or negative cashflow depths have the wrong sign")
    inputs = CcsMporCubeInputs(cube, scenarios, digests[1], flows, raw_closeout, closeout)
    return SavedCcsCubeInputs(inputs, (cube_path, scenario_path), digests)


def build_saved_ccs_xva_bundle(source: Path, bundle_factory, *, paths: OreRunPaths | None = None):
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
        source, include_ccs_calibration_market=False, saved_cube_consumer=True, paths=paths)
    contract = source_netting_contract(assembly, saved_cube_consumer=True)
    configured = ET.parse(assembly.simulation_source.path).getroot()
    policy = resolve_saved_ccs_replay_policy(configured, p, flow_flag, assembly.asof, contract)
    from ingot.adapters.scenario_inputs.exposure_paired_option_book import ExposurePairedOptionBook
    from ingot.adapters.scenario_inputs.exposure_paired_option_flows import require_paired_option_flow_scope
    if isinstance(contract.book, ExposurePairedOptionBook) and policy.store_flows:
        require_paired_option_flow_scope(contract.book)
    output = report_output_directory(source, root=root, paths=paths)
    saved = _bind_cubes(output, p, assembly, contract.book, policy)
    lineage = read_saved_ccs_lineage(output, dict(zip(
        (path.name for path in saved.paths), saved.digests, strict=True)))
    reports = render_ccs_mpor_reports(assembly, contract, saved.inputs, policy)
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
        ("active cash CSA; " if contract.active_terms else "inactive CSA; ")
        + (f"paired {policy.mpor_mode}/NoLag; " if policy.paired else "")
        + "CCS XVA from saved native cubes; no simulated paths",
        ({"name": "xva", "analytic": "xva", "requested": True, "status": "COMPLETE",
          "output_files": tuple(reports), "row_count": None, "blockers": (),
          **lineage.metadata,
          "input_sha256": {path.name: digest for path, digest in zip(input_paths, digests, strict=True)}},
         {"name": "xva_supplemental_native_reports", "analytic": "xva", "requested": True,
          "status": "DEFERRED", "output_files": (), "row_count": None,
          "blockers": ("native supplemental reports and scenario-cube re-export are not implemented",)}),
        protected_input_names=input_names)
