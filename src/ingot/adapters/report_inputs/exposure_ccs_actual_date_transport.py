"""Build bounded ActualDate paired CCS XVA inputs from source XML only."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ccs_payment_controls import read_ccs_payment_controls
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.model_inputs.cross_asset import OreProcessConfiguration
from ingot.adapters.report_inputs.exposure_ccs_mpor_reports import (
    CcsMporCubeInputs, bind_paired_closeout, render_ccs_mpor_reports,
)
from ingot.adapters.report_inputs.exposure_ccs_saved_policy import (
    SavedCcsReplayPolicy, resolve_saved_ccs_replay_policy,
)
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    SourceCCSNettingContract, source_netting_contract,
)
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import (
    bind_lgm_aggregation_values, stream_lgm_simulation_artifacts, stream_lgm_population_artifacts,
)
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import (
    price_exposure_heterogeneous_closeout_marks,
)
from ingot.adapters.scenario_inputs.ore_exposure_paths import OreExposureGeneratedPaths
from ingot.adapters.scenario_inputs.ore_exposure_generated_paths import OreExposurePopulation
from ingot.adapters.report_inputs.exposure_ccs_streaming_population import (
    MAX_SLAB, build_compact_paired_population, require_streamed_scope, needs_compact_population,
)
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import (
    NativeMporFlowDepths, build_ccs_mpor_flow_depths,
)
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import (
    build_calibrated_swap_marks, build_calibrated_paired_swap_marks,
)
from ingot.adapters.scenario_inputs.exposure_paired_option_book import ExposurePairedOptionBook
from ingot.adapters.scenario_inputs.exposure_paired_option_marks import build_paired_option_marks
from ingot.adapters.scenario_inputs.exposure_paired_option_flows import require_paired_option_flow_scope
from ingot.errors import UnsupportedInputError
from ingot.exposure.array_storage import Float64Array, NativeStoredFloat32Array
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube
from ingot.ore_definitions.simulation_artifacts import OreAggregationScenarioData
from ingot.reports.chunks import ReportChunks
from ingot.reports.minimal_setup_simulation import AggregationScenarioReportValues
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket

_SIM = frozenset({
    "active", "simulationConfigFile", "pricingEnginesFile", "baseCurrency", "observationModel",
    "cubeFile", "aggregationScenarioDataFileName", "storeFlows",
})
_XVA = frozenset({
    "active", "useXvaRunner", "csaFile", "cubeFile", "scenarioFile", "baseCurrency",
    "exposureProfiles", "exposureProfilesByTrade", "cva", "dva", "dvaName", "fva",
    "quantile", "rawCubeOutputFile", "netCubeOutputFile", "calculationType", "MporMode",
    "mporCashFlowMode", "cvaSensi", "allocationMethod",
})


@dataclass(frozen=True, slots=True)
class PairedActualDateTransport:
    trade_cube: ReportChunks
    scenarios: ReportChunks


@dataclass(frozen=True, slots=True)
class PairedActualDateRun:
    assembly: ExposureMarketAssembly
    contract: SourceCCSNettingContract
    policy: SavedCcsReplayPolicy
    paths: OreExposureGeneratedPaths | OreExposurePopulation
    market: LgmScenarioMarket | None
    default_cube: DiscountedMarkCube
    raw_closeout: TradeMarkCube | NativeRawCloseoutCube
    aggregation: AggregationScenarioReportValues
    flow_depths: NativeMporFlowDepths | None
    process: OreProcessConfiguration | None = None
    aggregation_owner: Float64Array | None = None

    def assert_sources_unchanged(self) -> None:
        self.assembly.assert_sources_unchanged()
        if sha256(self.contract.path.read_bytes()).hexdigest() != self.contract.sha256:
            raise UnsupportedInputError("paired CCS netting source changed during generation")

    def transports(self) -> PairedActualDateTransport:
        if isinstance(self.paths, OreExposurePopulation):
            trade, scenarios = stream_lgm_population_artifacts(
                self.paths, self.default_cube, self.assembly, closeout_raw_cube=self.raw_closeout,
                aggregation_values=self.aggregation, flow_depths=self.flow_depths, process=self.process)
        else:
            trade, scenarios = stream_lgm_simulation_artifacts(
                self.paths, self.market, self.default_cube, self.assembly,
                closeout_raw_cube=self.raw_closeout, aggregation_values=self.aggregation,
                flow_depths=self.flow_depths, process=self.process)
        return PairedActualDateTransport(trade, scenarios)

    def xva_reports(self):
        selected = dict(self.aggregation.values)
        keys = self.aggregation.keys
        values = (self.aggregation_owner.array if self.aggregation_owner is not None else
                  np.stack(tuple(selected[name].values for _, name in keys), axis=-1))
        dates, samples, _ = values.shape
        values.setflags(write=False)
        scenarios = OreAggregationScenarioData(dates, samples, keys, values, values.size)
        provenance = sha256()
        provenance.update(self.default_cube.identity.run_id.encode())
        provenance.update(repr((self.aggregation.observation_dates, self.aggregation.path_ids, keys)).encode())
        provenance.update(memoryview(values).cast("B"))
        flows = (self.flow_depths.bind(self.default_cube)[:, :, 1:, :]
                 if self.flow_depths is not None else None)
        inputs = CcsMporCubeInputs(
            default=self.default_cube, scenarios=scenarios, scenario_sha256=provenance.hexdigest(),
            flows=flows, raw_closeout=self.raw_closeout,
            closeout=bind_paired_closeout(self.default_cube, self.raw_closeout, scenarios))
        return render_ccs_mpor_reports(self.assembly, self.contract, inputs, self.policy)


def build_paired_actual_date_run(assembly: ExposureMarketAssembly, *,
                                 scenario_backend: str = "numpy",
                                 path_batch_size: int | None = None,
                                 streaming_batch_size: int | None = None) -> PairedActualDateRun:
    """Build paired marks and default-date factors without reading output files."""
    if scenario_backend != "numpy":
        raise UnsupportedInputError("paired CCS ActualDate requires the NumPy backend")
    active = assembly.report_request.active_by_name
    if set(active) not in ({"npv", "simulation", "xva"}, {"npv", "cashflow", "simulation", "xva"}):
        raise UnsupportedInputError("paired CCS transport requires NPV, simulation and XVA source analytics")
    # Resolve the same NoLag netting rules as saved replay, but price on paths
    # generated above the numerical surface. The adapter never reads cubes.
    contract = source_netting_contract(assembly, saved_cube_consumer=True)
    p = contract.params
    model_source = assembly.simulation_source.path.read_bytes()
    if sha256(model_source).hexdigest() != assembly.simulation_source.source_sha256:
        raise UnsupportedInputError("paired CCS simulation source changed during generation")
    configured = ET.fromstring(model_source)
    sim = active["simulation"]
    policy = resolve_saved_ccs_replay_policy(
        configured, p, sim.parameter("storeFlows", "N"), assembly.asof, contract)
    grid = policy.simulation.date_grid
    payments = read_ccs_payment_controls(assembly.report_request)
    extras = (sim.parameters.keys() - _SIM) | (p.keys() - _XVA)
    if extras:
        raise UnsupportedInputError(f"unsupported paired CCS parameters: {', '.join(sorted(extras))}")
    sticky = policy.mpor_mode == "StickyDate"
    if (not policy.paired or not contract.active_terms
            or policy.currency != assembly.report_request.base_currency
            or sim.parameter("baseCurrency") != policy.currency
            or p.get("useXvaRunner", "N") != "N" or p.get("fva", "N") != "N"
            or p.get("fvaBorrowingCurve") or p.get("fvaLendingCurve")
            or p.get("allocationMethod", "None") != "None"
            or (p.get("dva", "N") == "Y") != bool(p.get("dvaName"))
            or payments.ordinary_include_payment_date or payments.exposure_include_payment_date
            or assembly.report_request.setup_parameters.get("includeTodaysCashFlows", "N") != "N"
            or grid is None or grid.close_out_grid is None
            or policy.simulation.grid.kind != "uniform"
            or policy.simulation.day_counter != "Actual/Actual (ISDA)"):
        raise UnsupportedInputError("paired CCS transport requires a supported NoLag grid and controls")
    if isinstance(contract.book, ExposurePairedOptionBook) and policy.store_flows:
        require_paired_option_flow_scope(contract.book)
    if not sticky and policy.payment.value != "BothPay" and not policy.store_flows:
        raise UnsupportedInputError("paired CCS non-BothPay requires stored signed flows")
    paired = grid.close_out_grid
    if any(close <= start for start, close in paired.valuation_to_close_out):
        raise UnsupportedInputError("paired CCS union grid exceeds verified transport support")
    if streaming_batch_size is None and needs_compact_population(contract, policy, paired, model_source):
        # The original materialized route remains capped. Only the explicitly
        # admitted compact source shape can use the bounded forward producer.
        try:
            require_streamed_scope(contract, policy, paired, model_source, MAX_SLAB)
        except (UnsupportedInputError, ValueError) as exc:
            union_cells = len(paired.dates) * policy.simulation.samples * len(contract.book.trade_ids)
            message = ("paired CCS union grid exceeds verified transport support" if union_cells > 1_000_000
                       else "aggregation scenario dimensions exceed the selected source support")
            raise UnsupportedInputError(message) from exc
        streaming_batch_size = MAX_SLAB
    if streaming_batch_size is not None:
        if path_batch_size is not None:
            raise UnsupportedInputError("streamed path generation and legacy batch override are exclusive")
        compact = build_compact_paired_population(assembly, contract, policy, paired, model_source,
                                                   slab=streaming_batch_size)
        result = PairedActualDateRun(assembly, contract, policy, compact.population, None,
                                     compact.default_cube, compact.closeout_cube, compact.aggregation,
                                     compact.flows, aggregation_owner=compact.aggregation_owner)
        result.assert_sources_unchanged()
        return result
    process = None
    option_book = isinstance(contract.book, ExposurePairedOptionBook)
    if not sticky and not option_book:
        run, default_cube, closeout_cube = build_calibrated_paired_swap_marks(
            assembly, contract.book, path_batch_size=path_batch_size)
    else:
        # Frozen-clock and mixed-option paths remain on their existing full
        # mark producer until independently verified on path slabs.
        if path_batch_size is not None:
            raise UnsupportedInputError("paired path slab override requires ActualDate swap book")
        if option_book:
            run, union_raw, union_stored, process = build_paired_option_marks(assembly, contract.book, sticky=sticky)
        else:
            run, _, union_raw, union_stored = build_calibrated_swap_marks(
                assembly, contract.book, paired_sticky_date=True)
        default_cube, closeout_cube = _legacy_paired_depths(
            assembly, run, union_raw, union_stored, paired, sticky=sticky)
    if run.generated_paths.closeout_grid != paired:
        raise UnsupportedInputError("generated CCS closeout grid differs from selected source")
    dates = default_cube.dates
    aggregation = bind_lgm_aggregation_values(run.pricing_market, model_source, dates[1:], max_cells=1_000_000)
    flows = build_ccs_mpor_flow_depths(assembly, run, contract.book, default_cube) if policy.store_flows else None
    result = PairedActualDateRun(assembly, contract, policy, run.generated_paths,
                                 run.pricing_market, default_cube, closeout_cube, aggregation, flows, process)
    result.assert_sources_unchanged()
    return result


def _legacy_paired_depths(assembly, run, union_raw, union_stored, paired, *, sticky):
    """Existing full-mark route for frozen and mixed-option closeouts."""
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
    if sticky:
        frozen, pairs = price_exposure_heterogeneous_closeout_marks(
            SimpleNamespace(assembly=assembly, calibrated_run=run), union_raw.trade_ids)
        if frozen.identity != union_raw.identity or pairs != paired.valuation_to_close_out:
            raise UnsupportedInputError("frozen CCS closeout marks differ from selected source")
        raw = np.stack([frozen.values_by_trade[t][closeouts].T for t in union_raw.trade_ids]).astype(np.float32)
    else:
        raw = union_raw.marks.array[:, :, closeouts].astype(np.float32)
    raw[:, :, 0] = stored[:, :, 0]
    # The sparse cube has a single t0 field. Depth one is raw, including
    # float32 storage narrowing; its date labels are the paired default rows.
    closeout_cube = TradeMarkCube(union_raw.trade_ids, dates, raw, *axes)
    return default_cube, closeout_cube

def build_paired_actual_date_transport(source: Path) -> PairedActualDateTransport:
    """Build transport only, for callers exporting the source-generated cubes."""
    result = build_paired_actual_date_run(assemble_exposure_market(source))
    transport = result.transports()
    result.assert_sources_unchanged()
    return transport
