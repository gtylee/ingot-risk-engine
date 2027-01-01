"""Bounded paired source transport, retaining only native default-date data."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import (
    _aggregation_periods, _unique_names, bind_lgm_aggregation_values,
)
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import NativeMporFlowDepths, build_ccs_mpor_flow_depths
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import iter_calibrated_actual_date_runs
from ingot.adapters.scenario_inputs.exposure_swap_path_batches import fill_paired_native_depths, _check_marks
from ingot.adapters.scenario_inputs.exposure_swap_path_marks import price_portfolio_marks
from ingot.adapters.scenario_inputs.ore_exposure_generated_paths import OreExposurePopulation
from ingot.errors import UnsupportedInputError
from ingot.exposure.array_storage import Float64Array, NativeStoredFloat32Array
from ingot.exposure.kernels import DiscountedMarkCube
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.reports.minimal_setup_simulation import AggregationScenarioReportValues

# An explicit first large-grid admission, not a general relaxation of caps.
MAX_DATES = 242
MAX_PATHS = 2048
MAX_TRADES = 3
MAX_KEYS = 5
MAX_CURRENCIES = 5
MAX_SLAB = 256


@dataclass(frozen=True, slots=True)
class CompactPairedPopulation:
    population: OreExposurePopulation
    default_cube: DiscountedMarkCube
    closeout_cube: NativeRawCloseoutCube
    aggregation: AggregationScenarioReportValues
    aggregation_owner: Float64Array
    flows: NativeMporFlowDepths | None


def selected_aggregation_keys(raw, currency):
    """The exact configured default aggregation keys, shared by admission and sink."""
    from xml.etree import ElementTree as ET
    root = ET.fromstring(raw)
    indices = _unique_names(root, "./Market/AggregationScenarioDataIndices/Index")
    currencies = _unique_names(root, "./Market/AggregationScenarioDataCurrencies/Currency")
    return tuple((0, name) for name in sorted(indices)) + tuple(
        (1, code) for code in sorted(set(currencies) - {currency})) + ((2, ""),)


def needs_compact_population(contract, policy, paired, raw):
    samples = policy.simulation.samples
    return (len(paired.dates) * samples * len(contract.book.trade_ids) > 1_000_000
            or len(paired.valuation_dates) * samples * len(selected_aggregation_keys(raw, policy.currency)) > 1_000_000)


def _supported_streamed_csa_terms(terms, reporting_currency):
    """Return whether exact daily 2W CSA amount profiles have source evidence.

    These amount fields have general nonnegative cash semantics in the shared
    collateral ledger. Keep the remaining term, currency, timing and market
    boundaries exact; no amount-specific source shape is assumed.
    """
    common = (terms is not None and terms.bilateral and terms.active
        and terms.call_frequency == terms.post_frequency == "1D"
        and terms.margin_period_of_risk == "2W" and terms.margin_period_days == 14
        and terms.independent_amount_type == "FIXED"
        and terms.independent_amount_held == 0.0
        and terms.remuneration_spread_pay == terms.remuneration_spread_receive == 0.0)
    if not common:
        return False
    amounts = (terms.threshold_pay, terms.threshold_receive,
               terms.minimum_transfer_amount_pay, terms.minimum_transfer_amount_receive)
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in amounts):
        return False
    if terms.currency == reporting_currency == "EUR":
        return (terms.remuneration_index == "EUR-EONIA"
                and terms.eligible_collateral_currencies == ("EUR",))
    if reporting_currency == "EUR" and terms.currency == "USD":
        return (terms.remuneration_index == "USD-FedFunds"
                and terms.eligible_collateral_currencies == ("USD",))
    return False


def require_streamed_scope(contract, policy, paired, raw, slab):
    """Bound both retained outputs and one union-grid pricing workspace."""
    from xml.etree import ElementTree as ET
    from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
    root = ET.fromstring(raw)
    keys = selected_aggregation_keys(raw, policy.currency)
    key_count = len(keys)
    model_currencies = _unique_names(root, "./CrossAssetModel/Currencies/Currency")
    terms = next(iter(contract.active_terms.values()), None)
    simple_terms = _supported_streamed_csa_terms(terms, policy.currency)
    monthly = policy.simulation.grid.kind == "uniform" and policy.simulation.grid.spacing is not None
    monthly = monthly and (policy.simulation.grid.spacing.amount, policy.simulation.grid.spacing.unit) == (1, "M")
    supported_process = (policy.simulation.sequence == "SobolBrownianBridge"
        and policy.simulation.ordering == "Steps" and policy.simulation.direction_integers == "JoeKuoD7"
        and policy.simulation.discretization == "Exact"
        and policy.simulation.day_counter == "Actual/Actual (ISDA)")
    if (not isinstance(contract.book, ExposureSwapPortfolio) or policy.mpor_mode != "ActualDate"
            or not policy.paired or len(contract.active_terms) != 1
            or set(contract.active_terms) != set(contract.counterparty_by_netting_set)
            or not simple_terms or not monthly or not supported_process
            or (paired.lag.amount, paired.lag.unit) != (2, "W")
            or not 0 < len(paired.valuation_dates) <= MAX_DATES
            or not 0 < len(paired.dates) <= 2 * MAX_DATES
            or not 0 < policy.simulation.samples <= MAX_PATHS
            or not 0 < len(contract.book.trade_ids) <= MAX_TRADES
            or not 0 < key_count <= MAX_KEYS
            or not 0 < len(model_currencies) <= MAX_CURRENCIES
            or type(slab) is not int or not 0 < slab <= MAX_SLAB):
        raise UnsupportedInputError("paired streaming exceeds verified compact source admission")
    return keys



def validate_compact_model(raw, policy):
    """Resolve the full model before extending producer or replay resources.

    Match the producer source-family and process controls explicitly. The
    low-level IR/FX parser alone does not classify uncorrelated extra factors.
    """
    from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
    from xml.etree import ElementTree as ET
    from ingot.adapters.ore_exposure_source import (
        ExposureSourceError, classify_unsupported_factor_families, require_static_simulation_volatility,
    )
    unsupported = classify_unsupported_factor_families(raw)
    if unsupported:
        raise UnsupportedInputError("paired compact model declares unsupported factor families: " + ", ".join(unsupported))
    market = ET.fromstring(raw).find("./Market")
    if market is None:
        raise UnsupportedInputError("paired compact model requires Simulation/Market")
    try:
        require_static_simulation_volatility(market, "FxVolatilities")
        require_static_simulation_volatility(market, "CapFloorVolatilities")
    except ExposureSourceError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    parsed = parse_ore_simulation_model(raw)
    model = parsed.cross_asset
    if (model.domestic_currency != policy.currency or model.measure != "LGM"
            or model.discretization != "Exact" or parsed.process.scenario != "Simple"
            or not 0 <= parsed.process.seed <= 2**32 - 1
            or len(model.currencies) > MAX_CURRENCIES or len(model.factor_order) > 2 * MAX_CURRENCIES - 1
            or parsed.process.samples != policy.simulation.samples
            or parsed.process.seed != policy.simulation.seed):
        raise UnsupportedInputError("paired compact model differs from resolved IR/FX source identity")

def build_compact_paired_population(assembly, contract, policy, paired, raw, *, slab):
    expected_keys = require_streamed_scope(contract, policy, paired, raw, slab)
    validate_compact_model(raw, policy)
    key_count = len(expected_keys)
    samples, book = policy.simulation.samples, contract.book
    dates, ids = (assembly.asof, *paired.valuation_dates), book.trade_ids
    union_dates = (assembly.asof, *paired.dates)
    positions = {day: i for i, day in enumerate(union_dates)}
    default_rows = [positions[day] for day in dates]
    closeout_rows = [0, *(positions[day] for _, day in paired.valuation_to_close_out)]
    shape = len(ids), samples, len(dates)
    default, closeout = np.empty(shape, np.float32), np.empty(shape, np.float32)
    flow_values = np.empty((*shape, 2), np.float32) if policy.store_flows else None
    aggregation = np.empty((len(dates) - 1, samples, key_count), np.float64)
    initial = np.empty(len(ids), np.float64)
    population, keys, start = None, None, 0
    # Resolve immutable accrual periods once per population in the active
    # calendar context. Every slab still projects its own forward rates.
    periods = lru_cache(maxsize=MAX_KEYS)(_aggregation_periods)
    for run in iter_calibrated_actual_date_runs(assembly, path_batch_size=slab):
        generated, market = run.generated_paths, run.pricing_market
        paths = generated.scenarios
        if population is None:
            population = OreExposurePopulation.from_first_slab(generated, samples)
        stop = population.require_slab(generated, start)
        if (generated.closeout_grid != paired or paths.grid.calendar_dates != union_dates
                or market.fixing_update_dates != union_dates or stop - start > slab):
            raise UnsupportedInputError("compact source slab differs from selected union fixing grid")
        marks = price_portfolio_marks(assembly, run, book)
        _check_marks(marks, run, ids, book.maturities)
        fill_paired_native_depths(default, closeout, initial, marks,
                                  paths.numeraires[paths.measure_currency],
                                  default_rows, closeout_rows, start, stop, ids)
        del marks
        if flow_values is not None:
            values = default[:, start:stop]
            child = DiscountedMarkCube(ids, dates, NativeStoredFloat32Array.from_values(
                values, values.shape, name="stored paired child default marks"),
                paths.measure_currency, paths.grid.model_clock, paths.path_ids, paths.identity)
            signed = build_ccs_mpor_flow_depths(assembly, run, book, child)
            flow_values[:, start:stop] = signed.bind(child)
            del values, child, signed
        # The last consumer scans each index by date. Reuse the two bond
        # lookups of a forward without retaining every earlier path matrix.
        with market._moving_curve.sequential_node_reads():
            factors = bind_lgm_aggregation_values(
                market, raw, dates[1:], max_cells=1_000_000, _periods=periods)
        if keys is None:
            keys = factors.keys
        if (factors.keys != keys or keys != expected_keys or factors.path_ids != paths.path_ids
                or factors.observation_dates != dates[1:]):
            raise UnsupportedInputError("compact source aggregation identity differs across slabs")
        selected = dict(factors.values)
        for k, (_, qualifier) in enumerate(keys):
            aggregation[:, start:stop, k] = selected[qualifier].values
        start = stop
        del run, generated, market, paths, factors, selected
    if population is None or start != samples or keys is None:
        raise UnsupportedInputError("compact source slabs do not cover configured Samples")
    identity = population.identity
    axes = (identity.base_currency, population.grid.model_clock, identity.path_ids, identity)
    stored = DiscountedMarkCube(ids, dates, NativeStoredFloat32Array.from_values(
        default, shape, name="stored streamed paired default marks"), *axes)
    del default
    raw_closeout = NativeRawCloseoutCube(ids, dates, NativeStoredFloat32Array.from_values(
        closeout, shape, name="stored streamed paired raw closeouts"), *axes)
    del closeout
    flows = None if flow_values is None else NativeMporFlowDepths(
        ids, dates, identity, NativeStoredFloat32Array.from_values(
            flow_values, flow_values.shape, name="stored streamed signed flow depths"), paired=True)
    del flow_values
    owner = Float64Array.from_values(aggregation, aggregation.shape, name="streamed aggregation values")
    del aggregation
    matrix = owner.array
    values = AggregationScenarioReportValues(dates[1:], identity.path_ids, keys,
        tuple((qualifier, matrix[:, :, k]) for k, (_, qualifier) in enumerate(keys)))
    assembly.assert_sources_unchanged()
    return CompactPairedPopulation(population, stored, raw_closeout, values, owner, flows)
