"""Source-bound physical exercise/linear subset of an ORE Exposure portfolio.

Preserves the original ORE observation grid while using an independent dense
contractual date simulation for exercise, fixing and payment chronology. The
result is an independent source-calibrated diagnostic, not native Sobol replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_physical_exercise_trade
from ingot.adapters.scenario_inputs.exercise_event_market import enriched_grid, independent_exercise_market
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.adapters.scenario_inputs.exposure_product_closeout import _ledger, _mark_cube, _path_output_digest
from ingot.adapters.scenario_inputs.ore_mpor_credit import _source_hazard_curve
from ingot.collateral import PaidCashflowLedger
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, ExposureProfiles, NettingAssignments, NumerairePaths,
    XvaResult, aggregate_exposures, aggregate_raw_exposures, compute_cva_dva, deflate_marks,
    numeraire_paths_from_date_path,
)
from ingot.products.bermudan_swaption import _schedules
from ingot.products.swap_leg_builder import build_nonstandard_swap, coupon_legs
from ingot.scenario_pricing.lgm_exercise_paths import price_lgm_exercise_paths
from ingot.scenario_pricing.lgm_exercise_path_types import LgmExercisePathValues
from ingot.scenario_pricing.lgm_live_swap_paths import price_lgm_live_swap_paths


@dataclass(frozen=True, slots=True)
class SourceExerciseExposure:
    """Original observation marks plus enriched-date option and payment evidence."""
    observation_dates: tuple[date, ...]
    event_dates: tuple[date, ...]
    marks: Mapping[str, np.ndarray]
    paid_cashflows: Mapping[str, np.ndarray]
    option_values: Mapping[str, LgmExercisePathValues]
    raw_exposures: Mapping[str, ExposureProfiles]
    trade_exposures: Mapping[str, ExposureProfiles]
    deflated_exposures: Mapping[str, DeflatedExposureProfiles]
    adjustments: Mapping[str, XvaResult]
    payment_ledgers: Mapping[str, PaidCashflowLedger]
    numeraires: NumerairePaths
    event_numeraires: NumerairePaths
    source_sha256: Mapping[str, str]
    excluded: Mapping[str, str]
    complete_netting_sets: tuple[str, ...]
    calibration_model_fingerprint: str
    calibration_targets: int
    scope: str = "independent_enriched_event_domestic_lgm_source_subset"


def _pydate(d):
    return date(d.year(), d.month(), d.dayOfMonth())


def _event_dates(underlying, asof):
    fixed, floating = _schedules(underlying, allow_resolved=True)
    legs = coupon_legs(build_nonstandard_swap(underlying, fixed, floating))
    days = {_pydate(c.date()) for leg in legs for c in leg if _pydate(c.date()) > asof}
    days.update(_pydate(underlying.index.fixingDate(floating[i]))
                for i in range(len(floating)-1)
                if _pydate(underlying.index.fixingDate(floating[i])) > asof)
    return days


def _source_credit(assembly, ore_xml, netting_sets, counterparties, dates):
    root = ET.parse(ore_xml).getroot()
    analytic = root.find("./Analytics/Analytic[@type='xva']")
    if (analytic is None or analytic.findtext("./Parameter[@name='active']") != "Y"
            or analytic.findtext("./Parameter[@name='cva']") != "Y"):
        raise ValueError("source exercise path diagnostic requires active CVA")
    if analytic.findtext("./Parameter[@name='dva']", "N") != "N":
        raise ValueError("exercise source slice supports only configured unilateral CVA")
    csa_file = analytic.findtext("./Parameter[@name='csaFile']")
    if not csa_file:
        raise ValueError("source CVA requires explicit CSA file")
    csa_path = (Path(ore_xml).parent / csa_file).resolve()
    csa_raw = csa_path.read_bytes()
    csa = ET.fromstring(csa_raw)
    inactive = {node.findtext("NettingSetId") for node in csa.findall("NettingSet")
                if node.findtext("ActiveCSAFlag") == "false"}
    if not set(netting_sets) <= inactive:
        raise ValueError("source exercise CVA slice requires explicitly inactive CSAs")
    role = assembly.roles["pricing"].selector
    default_curves = role.objects.get("DefaultCurves")
    if default_curves is None:
        raise ValueError("source pricing role lacks selected counterparty credit curves")
    files = assembly.source_files
    credits = {}
    for netting in netting_sets:
        cp = counterparties[netting]
        curve = _source_hazard_curve(
            curve_config_text=files["curveConfigFile"].read_text(),
            conventions_text=files["conventionsFile"].read_text(),
            market_text=files["marketDataFile"].read_text(), asof=assembly.asof,
            curve_reference=default_curves.values[cp],
            role_configuration=role.selected_configuration,
            role_source_id=default_curves.source_ids[cp],
        )
        credits[netting] = (curve, tuple(curve.survival(day) for day in dates))
    return credits, sha256(csa_raw).hexdigest()


def build_source_exercise_exposure(
    ore_xml: str | Path, *, training_count: int = 1024, evaluation_count: int = 1024,
    training_seed: int = 2718, evaluation_seed: int = 3141,
) -> SourceExerciseExposure:
    """Run source-calibrated physical option and fixed/Ibor swap subset to CVA."""
    if training_seed == evaluation_seed:
        raise ValueError("independent exercise training and evaluation seeds must differ")
    source = build_exposure_linear_calibrated_run(ore_xml, path_count=1)
    source_market = source.calibrated_run.pricing_market
    assembly = source.assembly
    assembly.assert_sources_unchanged()
    asof = assembly.asof
    files = assembly.source_files
    raw = files["portfolioFile"].read_bytes()
    if sha256(raw).hexdigest() != assembly.source_sha256["portfolioFile"]:
        raise ValueError("exercise portfolio source changed after market assembly")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise ValueError("exercise source must be a Portfolio")
    options, live, excluded, assignments, counterparties = {}, {}, {}, {}, {}
    all_assignments = {}
    event_dates = set()
    resolver = dict(calendar_resolver=_calendar, day_counter_resolver=day_counter,
                    index_resolver=make_index)
    for trade in root.findall("./Trade"):
        trade_id = trade.get("id", "").strip()
        netting = trade.findtext("./Envelope/NettingSetId")
        cp = trade.findtext("./Envelope/CounterParty")
        kind = trade.findtext("./TradeType")
        if (not trade_id or not netting or not cp or trade_id in all_assignments
                or (netting in counterparties and counterparties[netting] != cp)):
            raise ValueError("source exercise requires unique trade IDs and one counterparty per netting set")
        all_assignments[trade_id] = netting
        counterparties[netting] = cp
        try:
            if kind == "Swap":
                data = trade.find("./SwapData")
                if data is None or any(child.tag != "LegData" for child in data):
                    raise ValueError("source live swap requires only its represented legs")
                underlying = resolve_fixed_ibor_underlying(data, **resolver)
                live[trade_id] = underlying
            elif kind in {"Swaption", "CallableSwap"}:
                item = resolve_ore_physical_exercise_trade(trade, asof=asof, **resolver)
                underlying = item.underlying
                options[trade_id] = item
                if item.callable_swap:
                    live[trade_id] = underlying
                event_dates.update(item.terms.notice_dates)
                event_dates.update(item.terms.fee_payment_dates)
                if item.premium_date is not None:
                    event_dates.add(item.premium_date)
            else:
                raise ValueError(f"unsupported source product {kind}")
            if underlying.currency != source_market.measure_currency:
                raise ValueError("only selected domestic currency exercise/linear contracts are supported")
            event_dates.update(_event_dates(underlying, asof))
            assignments[trade_id] = netting
        except ValueError as exc:
            live.pop(trade_id, None)
            options.pop(trade_id, None)
            excluded[trade_id] = str(exc)
    if not options:
        raise ValueError("no supported physical exercise contracts")

    grid = enriched_grid(source_market, event_dates)
    training = independent_exercise_market(source_market, grid, seed=training_seed, count=training_count)
    evaluation = independent_exercise_market(source_market, grid, seed=evaluation_seed, count=evaluation_count)
    fixings = parse_global_fixings(files["fixingDataFile"].read_text())
    def observed(underlying):
        return {day: value for (index, day), value in fixings.items()
                if index == underlying.projection_index_id and day <= asof}
    option_values = {}
    dates = grid.calendar_dates
    shape = (len(dates), evaluation_count)
    marks, paid, named_flows = {}, {}, {}
    for trade_id in assignments:
        mark, payments, flows = np.zeros(shape), np.zeros(shape), {}
        if trade_id in live:
            u = live[trade_id]
            priced = price_lgm_live_swap_paths(u, evaluation, historical_fixings=observed(u))
            mark += priced.marks
            payments += priced.paid_cashflows
            flows["live-coupon"] = priced.paid_cashflows
        if trade_id in options:
            item = options[trade_id]
            option = price_lgm_exercise_paths(
                item.underlying, item.terms, trade_id=trade_id, long=item.long,
                market=evaluation, training_market=training,
                projection_index=item.underlying.projection_index_id,
                calendar_resolver=_calendar, historical_fixings=observed(item.underlying),
            )
            option_values[trade_id] = option
            mark += option.raw_marks
            payments += option.paid_coupon_cashflows + option.paid_fee_cashflows
            flows["exercise-coupon"] = option.paid_coupon_cashflows
            flows["exercise-fee"] = option.paid_fee_cashflows
            if item.premium_date is not None and item.premium_date > asof:
                premium_paid = np.zeros(shape)
                premium_paid[dates.index(item.premium_date)] = item.signed_premium
                payments += premium_paid
                flows["premium"] = premium_paid
                for row, valuation in enumerate(dates):
                    if valuation < item.premium_date:
                        mark[row] += evaluation.cashflow_mark(item.underlying.currency,
                            item.signed_premium, valuation, item.premium_date)
        mark.setflags(write=False)
        payments.setflags(write=False)
        marks[trade_id], paid[trade_id], named_flows[trade_id] = mark, payments, flows
    observation_dates = source_market.paths.grid.calendar_dates
    observation_rows = tuple(dates.index(day) for day in observation_dates)
    ccy = evaluation.measure_currency
    identity = evaluation.paths.identity
    observed_marks = {key: value[list(observation_rows)] for key, value in marks.items()}
    ids = tuple(assignments)
    mark_cube = _mark_cube(ids, observation_dates, observed_marks, identity)
    assoc = NettingAssignments(ids, tuple(assignments.values()))
    numeraire = numeraire_paths_from_date_path(observation_dates,
        evaluation.paths.numeraires[ccy][list(observation_rows)], clock_id=identity.day_counter,
        identity=identity)
    raw_exposures = aggregate_raw_exposures(mark_cube, assoc)
    trade_exposures = aggregate_raw_exposures(mark_cube, NettingAssignments(ids, ids))
    deflated = aggregate_exposures(deflate_marks(mark_cube, numeraire), assoc)
    resolved_credit, csa_hash = _source_credit(assembly, ore_xml, set(assignments.values()),
                                               counterparties, observation_dates)
    adjustments = {}
    for netting, profile in deflated.items():
        curve, survival = resolved_credit[netting]
        credit = CreditInputs(observation_dates, survival, (1.0,) * len(observation_dates),
            curve.recovery, 1.0, identity.day_counter, curve.source_digest)
        adjustments[netting] = compute_cva_dva(profile, credit)
    # Event-date payments stay on the enriched contract grid; observation-date
    # marks alone must never be re-used as if they were paid cashflows.
    ledger_cube = _mark_cube(ids, dates, marks, identity)
    ledgers = {}
    for ns in raw_exposures:
        lines, arrays = [], {}
        for trade_id, flows in named_flows.items():
            if assignments[trade_id] != ns:
                continue
            for kind, matrix in flows.items():
                arrays[json.dumps((trade_id, kind))] = matrix
                for day, row in zip(dates, matrix):
                    if np.any(row != 0):
                        lines.append((day, json.dumps((trade_id, kind, day.isoformat())), row))
        digest = _path_output_digest(dates, identity, arrays)
        ledgers[ns] = _ledger(ns, ledger_cube, lines, digest)
    complete = tuple(ns for ns in raw_exposures if all(
        trade in assignments for trade, assigned in all_assignments.items() if assigned == ns))
    hashes = dict(assembly.source_sha256) | dict(source.calibrated_run.generated_paths.source_sha256) | {"csaFile": csa_hash}
    event_numeraire = numeraire_paths_from_date_path(dates, evaluation.paths.numeraires[ccy],
        clock_id=identity.day_counter, identity=identity)
    targets = sum(
        len(params.alpha_values) for _, params in source_market.spec.rate_params) + sum(
        len(factor.sigma_values) for factor in source_market.spec.fx_factors)
    def frozen(mapping): return MappingProxyType(mapping)
    for matrix in observed_marks.values():
        matrix.setflags(write=False)
    return SourceExerciseExposure(observation_dates, dates, frozen(observed_marks), frozen(paid),
        frozen(option_values), frozen(raw_exposures), frozen(trade_exposures), frozen(deflated),
        frozen(adjustments), frozen(ledgers), numeraire, event_numeraire, frozen(hashes), frozen(excluded),
        complete, source_market.paths.model_spec_fingerprint, targets)
