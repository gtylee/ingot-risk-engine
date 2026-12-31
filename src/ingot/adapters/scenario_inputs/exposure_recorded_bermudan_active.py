"""Native ActualDate/BothPay NoLag replay for complete recorded exercise nets."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.ore_csa_source import (
    assert_opening_balances_unchanged, bind_ore_csa_source, read_opening_balances,
)
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.source_binding import BoundSourceFile
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    _source_remuneration_ledger, active_terms_from_source, build_active_csa_mpor_netting_result,
)
from ingot.adapters.scenario_inputs.exposure_product_closeout import _mark_cube
from ingot.adapters.scenario_inputs.exposure_observation_exercise import ObservationExerciseExposure
from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_closeout import (
    _recorded_bermudan_closeout_inputs, recorded_cash_bermudan_closeout_inputs,
    recorded_mixed_bermudan_closeout_inputs,
)
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.collateral.active_adjustments import active_collateral_increments
from ingot.exposure import DiscountedMarkCube, NettingAssignments, TradeMarkCube, aggregate_exposures, deflate_marks
from ingot.exposure.kernels import numeraire_paths_from_date_path


@dataclass(frozen=True, slots=True)
class RecordedBermudanActiveCsa:
    default_cube: DiscountedMarkCube
    raw_closeout_cube: TradeMarkCube
    exposure_by_net: Mapping[str, OreSymmetricDefaultExposure]
    discount_factors: tuple[float, ...]
    collateral_increments: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    opening_balance_source: BoundSourceFile | None = None


def apply_recorded_bermudan_active_csa(
    run: ObservationExerciseExposure, *, quantile: float,
) -> ObservationExerciseExposure:
    """Keep the full mark grid for consumers and use only default dates for public XVA."""
    assembly = run.source.assembly
    market = run.source.calibrated_run.pricing_market
    xva = assembly.report_request.active_by_name["xva"]
    grid = run.source.calibrated_run.generated_paths.closeout_grid
    params = ET.parse(assembly.source_files["simulationFile"]).getroot()
    sim = params.find("Parameters")
    if (sim is None or grid is None or grid.mode != "ActualDate" or grid.lag.amount <= 0
            or xva.parameter("calculationType") != "NoLag"
            or xva.parameter("mporCashFlowMode") != "BothPay"
            or sim.findtext("storeFlows", "N").strip().upper() != "N"
            or sim.findtext("storeCreditStateNPVs", "0").strip() != "0"
            or any(xva.parameter(flag, "N") != "N" for flag in (
                "fva", "colva", "mva", "kva", "dim", "dynamicCredit", "cvaSensi",
                "fullInitialCollateralisation", "firstMporCollateralAdjustment",
                "flipViewXVA", "exposureProfilesUseCloseOutValues", "useDoublePrecisionCubes",
                "collateralFloor"))):
        raise ValueError("active recorded Bermudan exercise needs source ActualDate/NoLag/BothPay and unilateral CVA")
    active = set(run.source_netting_sets) & run.csa_source.active_netting_sets
    if active != set(run.source_netting_sets) or active != set(run.complete_netting_sets):
        raise ValueError("active recorded Bermudan exercise supports complete active legal nets only")
    raw_csa = run.csa_source.path.read_bytes()
    selected_terms = {net: active_terms_from_source(raw_csa, net) for net in sorted(active)}
    indices = {n.text for n in params.findall("./Market/AggregationScenarioDataIndices/Index")}
    currency = market.measure_currency
    for terms in selected_terms.values():
        if terms.currency != currency or terms.remuneration_index not in indices:
            raise ValueError("active recorded Bermudan CSA requires base-currency CSA with a selected remuneration index")
    opening_source, openings = None, {}
    if reference := xva.parameter("collateralBalancesFile"):
        root = ET.parse(assembly.entrypoint).getroot()
        opening_source = bind_ore_csa_source(
            assembly.entrypoint, root, reference, paths=assembly.run_paths, label="opening collateral source")
        openings = read_opening_balances(opening_source, selected_terms, currency)
    for net in selected_terms:
        # This also binds the signed settlement/premium ledger. BothPay pays
        # these contractual amounts normally: the ex-payment depth-one mark
        # is sufficient, so never add them a second time to closeout exposure.
        trade_ids = {tid for tid, ns in zip(run.assignments.trade_ids, run.assignments.netting_sets) if ns == net}
        cash_ids = run.recorded_cash_payments.keys()
        physical_ids = run.recorded_physical_payments.keys()
        if trade_ids <= physical_ids:
            _recorded_bermudan_closeout_inputs(run, netting_set=net, physical=True)
        elif trade_ids <= cash_ids:
            recorded_cash_bermudan_closeout_inputs(run, netting_set=net)
        else:
            recorded_mixed_bermudan_closeout_inputs(run, netting_set=net)

    pairs = tuple(grid.valuation_to_close_out)
    asof = assembly.asof
    dates = (asof, *(default for default, _ in pairs))
    future = (asof, *(closeout for _, closeout in pairs))
    index = {day: i for i, day in enumerate(run.dates)}
    at_default = [index[day] for day in dates]
    at_closeout = [index[day] for day in future]
    if not pairs or any(default >= closeout for default, closeout in pairs):
        raise ValueError("active recorded Bermudan requires a positive closeout horizon on every default date")
    ids = run.assignments.trade_ids
    identity = run.numeraires.identity
    nums = numeraire_paths_from_date_path(
        dates, market.paths.numeraires[market.measure_currency][at_default],
        clock_id=identity.day_counter, identity=identity)
    raw_default = _mark_cube(ids, dates, {tid: run.marks[tid][at_default] for tid in ids}, identity)
    default = deflate_marks(raw_default, nums)
    default = replace(default, values=np.asarray(default.values, dtype=np.float32))
    raw_closeout = _mark_cube(ids, dates, {
        tid: run.marks[tid][at_closeout].astype(np.float32).astype(float) for tid in ids
    }, identity)
    closeout = deflate_marks(raw_closeout, nums)
    trade_profiles = aggregate_exposures(default, NettingAssignments(ids, ids), quantile=quantile)
    history = load_exposure_fixings(assembly)
    exposures, credits, adjustments, collateral_increments = {}, {}, {}, {}
    for net, terms in selected_terms.items():
        remuneration = _source_remuneration_ledger(
            market, terms, historical_fixings=history, asof=asof,
            source_hashes=tuple(sorted(run.source_sha256.items())), update_dates=dates)
        credit = run.credit_by_netting_set[net]
        credits[net] = replace(
            credit, dates=dates, counterparty_survival=tuple(credit.counterparty_survival[i] for i in at_default),
            own_survival=tuple(credit.own_survival[i] for i in at_default))
        maturity = max(run.maturity_by_trade[tid] for tid, ns in zip(ids, run.assignments.netting_sets) if ns == net)
        result = build_active_csa_mpor_netting_result(
            default, run.assignments, terms, remuneration, credits[net], maturity=maturity,
            quantile=quantile, calculation_type="NoLag", closeout_cube=closeout,
            opening_vm=(openings[net].vm if net in openings else None))
        exposures[net] = result.exposure
        adjustments[net] = result.adjustments
        collateral_increments[net] = active_collateral_increments(
            result.exposure, terms, remuneration, nums.values)
    run.csa_source.assert_unchanged()
    assert_opening_balances_unchanged(opening_source)
    hashes = dict(run.source_sha256)
    if opening_source is not None:
        hashes["collateralBalancesFile"] = opening_source.sha256
    return replace(
        run, active_csa=RecordedBermudanActiveCsa(
            default, raw_closeout, MappingProxyType(exposures),
            tuple(run.discount_factors[i] for i in at_default),
            MappingProxyType(collateral_increments), opening_source),
        source_sha256=MappingProxyType(hashes),
        profiles_by_trade=MappingProxyType(trade_profiles),
        profiles_by_netting_set=MappingProxyType({net: ex.profiles for net, ex in exposures.items()}),
        credit_by_netting_set=MappingProxyType(credits), adjustments=MappingProxyType(adjustments),
    )
