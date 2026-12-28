"""Generate the bounded ActualDate paired CCS transports from source XML only."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_ccs_saved_policy import resolve_saved_ccs_replay_policy
from ingot.adapters.report_inputs.exposure_ccs_xva_source import source_netting_contract
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import stream_lgm_simulation_artifacts
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import build_calibrated_swap_marks
from ingot.errors import UnsupportedInputError
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube
from ingot.reports.chunks import ReportChunks


@dataclass(frozen=True, slots=True)
class PairedActualDateTransport:
    trade_cube: ReportChunks
    scenarios: ReportChunks


def build_paired_actual_date_transport(source: Path) -> PairedActualDateTransport:
    """Build paired marks and default-date scenario factors; do not run XVA."""
    assembly = assemble_exposure_market(source)
    active = assembly.report_request.active_by_name
    if set(active) != {"npv", "simulation", "xva"}:
        raise UnsupportedInputError("paired CCS transport requires NPV, simulation and XVA source analytics")
    # Resolve the same NoLag netting rules as saved replay, but price on paths
    # generated above the numerical surface. The adapter never reads cubes.
    contract = source_netting_contract(assembly, saved_cube_consumer=True)
    p = contract.params
    configured = ET.parse(assembly.simulation_source.path).getroot()
    sim = active["simulation"]
    policy = resolve_saved_ccs_replay_policy(
        configured, p, sim.parameter("storeFlows", "N"), assembly.asof, contract)
    grid = policy.simulation.date_grid
    if (not policy.paired or not policy.applies_gap_flows or policy.store_flows
            or policy.payment.value != "BothPay" or len(contract.active_terms) != 1
            or policy.currency != assembly.report_request.base_currency
            or sim.parameter("baseCurrency") != policy.currency
            or p.get("useXvaRunner", "N") != "N" or p.get("fva", "N") != "N"
            or p.get("fvaBorrowingCurve") or p.get("fvaLendingCurve")
            or p.get("allocationMethod", "None") != "None"
            or assembly.report_request.setup_parameters.get("includeTodaysCashFlows", "N") != "N"
            or policy.closeout_lag != "2W" or grid is None or grid.close_out_grid is None
            or policy.simulation.grid.kind != "uniform"
            or policy.simulation.day_counter != "Actual/Actual (ISDA)"):
        raise UnsupportedInputError("paired CCS transport supports only two-week ActualDate NoLag without stored flows")
    paired = grid.close_out_grid
    if (any(close <= start for start, close in paired.valuation_to_close_out)
            or len(paired.dates) * policy.simulation.samples * len(contract.book.trade_ids) > 1_000_000):
        raise UnsupportedInputError("paired CCS union grid exceeds verified transport support")

    run, _, union_raw, union_stored = build_calibrated_swap_marks(
        assembly, contract.book, paired_actual_date=True)
    generated_grid = run.generated_paths.closeout_grid
    if generated_grid != paired:
        raise UnsupportedInputError("generated CCS closeout grid differs from selected source")
    positions = {day: i for i, day in enumerate(union_raw.dates)}
    dates = (assembly.asof, *paired.valuation_dates)
    defaults = [positions[d] for d in dates]
    closeouts = [0, *(positions[close] for _, close in paired.valuation_to_close_out)]
    axes = (union_raw.currency, union_raw.clock_id, union_raw.path_ids, union_raw.identity)
    stored = union_stored.values.array[:, :, defaults]
    default_cube = DiscountedMarkCube(union_raw.trade_ids, dates, NativeStoredFloat32Array.from_values(
        stored, stored.shape, name="stored paired default marks"), *axes)
    raw = union_raw.marks.array[:, :, closeouts].astype(np.float32)
    # The sparse cube has a single t0 field. Depth one is raw, including
    # float32 storage narrowing; its date labels are the paired default rows.
    closeout_cube = TradeMarkCube(union_raw.trade_ids, dates, raw, *axes)
    trade, scenarios = stream_lgm_simulation_artifacts(
        run.generated_paths, run.pricing_market, default_cube, assembly,
        closeout_raw_cube=closeout_cube)
    assembly.assert_sources_unchanged()
    if sha256(contract.path.read_bytes()).hexdigest() != contract.sha256:
        raise UnsupportedInputError("paired CCS netting source changed during generation")
    return PairedActualDateTransport(trade, scenarios)
