"""Source-configured ORE observation-grid physical exercise diagnostics.

This route retains the native ordered stream and implements next-observation
exercise with native fixing backfills and scenario normal volatility decay.
The exact contractual-date independent policy remains separately available.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_physical_exercise_trade
from ingot.adapters.scenario_inputs.exposure_exercise_source import _source_credit
from ingot.adapters.scenario_inputs.bermudan_trade_calibration import TradeBermudanCalibration, fit_trade_bermudan
from ingot.scenario_pricing.lgm_bermudan_convolution import native_bermudan_continuation
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.adapters.scenario_inputs.exposure_product_closeout import _mark_cube
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.exposure import (CreditInputs, ExposureProfiles, NettingAssignments, NumerairePaths,
    XvaResult, aggregate_exposures, aggregate_raw_exposures, compute_cva_dva, deflate_marks,
    numeraire_paths_from_date_path)
from ingot.lifecycle.exercise import ExerciseStyle
from ingot.products.multileg_swaption import _year_month_length
from ingot.products.swap_leg_builder import option_underlying_payer
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings, price_lgm_swap_path_marks
from ingot.scenario_pricing.ore_observation_exercise import (ObservationExerciseMarks,
    apply_observation_exercise, compile_observation_swap_flows, fixed_annuity_paths,
    normal_option_continuation, rolled_normal_stddev)


@dataclass(frozen=True, slots=True)
class ObservationExerciseExposure:
    dates: tuple[date, ...]
    marks: Mapping[str, np.ndarray]
    deflated_marks: Mapping[str, np.ndarray]
    exercises: Mapping[str, ObservationExerciseMarks]
    raw_exposures: Mapping[str, ExposureProfiles]
    adjustments: Mapping[str, XvaResult]
    complete_netting_sets: tuple[str, ...]
    excluded: Mapping[str, str]
    numeraires: NumerairePaths
    source_sha256: Mapping[str, str]
    bermudan_calibrations: Mapping[str, TradeBermudanCalibration]
    scope: str = "native_observation_physical_exercise_and_linear_marks"


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _volatility_inputs(assembly, currency):
    source = ET.parse(assembly.source_files["simulationFile"]).getroot()
    vol = source.find("./Market/SwaptionVolatilities")
    if (vol is None or vol.findtext("Simulate") != "false"
            or currency not in [node.text for node in vol.findall("./Currencies/Currency")]):
        raise ValueError("native observation option lane needs a configured unsimulated normal swaption surface")
    role = assembly.roles["simulation"].selector
    selection = role.objects.get("SwaptionVolatilities")
    reference = selection.values.get(currency) if selection else None
    resolved = assembly.ccs_calibration_market.swaption_surfaces.get(reference)
    if resolved is None:
        raise ValueError("selected simulation swaption surface was not assembled")
    surface = resolved.surface
    if surface.volatilityType() != ql.Normal:
        raise ValueError("native observation option lane needs normal ATM swaption volatility")
    decay = vol.findtext("ReactionToTimeDecay")
    if decay not in {"ForwardVariance", "ConstantVariance"}:
        raise ValueError("native observation option lane requires explicit supported volatility decay")
    engine = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
    selected = engine.find("./Product[@type='EuropeanSwaption']")
    if selected is None or selected.findtext("Model") != "BlackBachelier" or selected.findtext("Engine") != "BlackBachelierSwaptionEngine":
        raise ValueError("native observation European lane requires selected Black/Bachelier engine")
    return surface, decay


def build_observation_exercise_exposure(ore_xml: str | Path, *, path_count: int | None = None) -> ObservationExerciseExposure:
    """Reprice supported physical European/Bermudan exercise at native grid observations."""
    run = build_exposure_linear_calibrated_run(ore_xml, path_count=path_count)
    assembly, market = run.assembly, run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    asof, currency = assembly.asof, market.measure_currency
    dates = market.paths.grid.calendar_dates
    files = assembly.source_files
    raw = files["portfolioFile"].read_bytes()
    if sha256(raw).hexdigest() != assembly.source_sha256["portfolioFile"]:
        raise ValueError("selected exercise portfolio source changed")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise ValueError("observation exercise source requires Portfolio")
    vol_surface, decay = _volatility_inputs(assembly, currency)
    fixings = parse_global_fixings(files["fixingDataFile"].read_text())
    resolver = dict(calendar_resolver=_calendar, day_counter_resolver=day_counter, index_resolver=make_index)
    live, options, flow_map, assignments, counterparties, exclusions, all_assignments = {}, {}, {}, {}, {}, {}, {}
    indices, fixing_days = {}, {}

    def compile(u, key, *, payer, cutoff=None, previous=False):
        if u.currency != currency or u.projection_index_id not in market.projection_curves:
            raise ValueError("observation exercise requires selected domestic named index curves")
        flows = compile_observation_swap_flows(u, key, payer=payer, cutoff=cutoff, retain_previous=previous)
        if not flows or {flow.leg_no for flow in flows} != {0, 1}:
            raise ValueError("both fixed/Ibor legs must be present in residual source swap")
        indices[u.projection_index_id] = u.index
        fixing_days[(key, 1)] = int(u.index.fixingDays())
        flow_map[key] = flows
        return key

    for trade in root.findall("./Trade"):
        tid = trade.get("id", "").strip()
        ns, cp = trade.findtext("./Envelope/NettingSetId"), trade.findtext("./Envelope/CounterParty")
        kind = trade.findtext("./TradeType")
        if not tid or not ns or not cp or tid in all_assignments or (ns in counterparties and counterparties[ns] != cp):
            raise ValueError("source trade/netting/counterparty identities must be explicit")
        all_assignments[tid], counterparties[ns] = ns, cp
        try:
            if kind == "Swap":
                data = trade.find("SwapData")
                if data is None or any(node.tag != "LegData" for node in data):
                    raise ValueError("only represented fixed/Ibor swap legs are supported")
                u = resolve_fixed_ibor_underlying(data, **resolver)
                live[tid] = compile(u, tid, payer=u.payer)
            else:
                item = resolve_ore_physical_exercise_trade(trade, asof=asof, **resolver)
                if item.terms.style not in {ExerciseStyle.EUROPEAN, ExerciseStyle.BERMUDAN}:
                    raise ValueError("native observation lane requires physical European or Bermudan")
                if item.terms.mid_coupon_exercise or item.terms.exercise_fees:
                    raise ValueError("broken-coupon/fee delivery not represented by native observation wrapper; use contractual-date route")
                if item.terms.notice_period.unit != "D":
                    raise ValueError("native observation exercise requires explicit day-based notice lag")
                u = item.underlying
                payer = option_underlying_payer(u.payer, long=item.long,
                    reverse_legs_for_long=u.reverse_option_legs_for_long)
                notices = item.terms.notice_dates
                is_bermudan = item.terms.style == ExerciseStyle.BERMUDAN
                key = compile(u, tid+"/option", payer=payer,
                              cutoff=None if is_bermudan else notices[0])
                residuals = tuple(compile(u, tid+f"/residual/{event}", payer=payer,
                                          cutoff=notice, previous=True)
                                  for event, notice in enumerate(notices))
                options[tid] = (item, key, residuals)
                if item.callable_swap:
                    live[tid] = compile(u, tid, payer=u.payer)
            assignments[tid] = ns
        except ValueError as exc:
            exclusions[tid] = str(exc)
            live.pop(tid,None); options.pop(tid,None)
            for key in (tid, tid+"/option", *(key for key in flow_map if key.startswith(tid+"/residual/"))):
                flow_map.pop(key,None); fixing_days.pop((key,1),None)
    if not options:
        raise ValueError("no supported physical European exercise source trades")
    # Report identities are contract IDs; internal synthetic residual IDs
    # must be distinct from all source trade IDs.
    if any(key in all_assignments for tid, (_, option, residuals) in options.items()
           for key in (option, *residuals)):
        raise ValueError("internal observation residual identity collides with source trade ID")
    all_flows = tuple(flow for flows in flow_map.values() for flow in flows)
    live_indices = {flow.index for flow in all_flows if flow.index and flow.pay_date > asof}
    active_legs = {(flow.trade_id,flow.leg_no) for flow in all_flows if flow.index and flow.pay_date > asof}
    bound = build_lgm_swap_path_bindings(all_flows, market,
        ibor_indices={key:indices[key] for key in live_indices},
        fixing_days_by_leg={key:fixing_days[key] for key in active_legs},
        observed_fixings={key:value for key,value in fixings.items() if key[1] <= asof})
    underlying_marks = price_lgm_swap_path_marks(bound).marks
    exercises, marks, trade_models = {}, {}, {}
    count = len(market.paths.path_ids)
    for tid in assignments:
        value = np.zeros((len(dates), count), dtype=float)
        if tid in live:
            value += underlying_marks[live[tid]]
        if tid in options:
            item, key, residuals = options[tid]
            notices = item.terms.notice_dates
            flows = flow_map[key]
            if item.terms.style == ExerciseStyle.BERMUDAN:
                fit = fit_trade_bermudan(assembly, market, item,
                                         max(flow.pay_date for flow in flows))
                trade_models[tid] = fit
                continuation = native_bermudan_continuation(bindings=bound, trade_id=key,
                    notices=notices, solver=fit.solver, model_clock=fit.clock,
                    notice_days=item.terms.notice_period.length)
            else:
                notice = notices[0]
                length, _ = _year_month_length(_qdate(min(flow.accrual_start for flow in flows)),
                                               _qdate(max(flow.pay_date for flow in flows)))
                annuity = fixed_annuity_paths(flows, market, until=notice)
                vol = tuple(rolled_normal_stddev(vol_surface, valuation=day, expiry=notice,
                            swap_length=length, decay_mode=decay) for day in dates)
                continuation = normal_option_continuation(underlying_marks[key], annuity, vol)
                continuation[np.asarray([day >= notice for day in dates])] = 0
            result = apply_observation_exercise(dates=dates, notices=notices, continuation=continuation,
                         residual_marks=tuple(underlying_marks[residual] for residual in residuals), long=item.long)
            exercises[tid] = result
            value += result.marks
            if item.premium_date is not None:
                for row, day in enumerate(dates):
                    if day < item.premium_date:
                        value[row] += market.cashflow_mark(currency, item.signed_premium, day,item.premium_date)
        value.setflags(write=False)
        marks[tid] = value
    identity = market.paths.identity
    ids = tuple(assignments)
    raw_cube = _mark_cube(ids, dates, marks, identity)
    assoc = NettingAssignments(ids, tuple(assignments.values()))
    numeraire = numeraire_paths_from_date_path(dates, market.paths.numeraires[currency],
        clock_id=identity.day_counter, identity=identity)
    raw_profiles = aggregate_raw_exposures(raw_cube, assoc)
    deflated = {tid: marks[tid] / market.paths.numeraires[currency] for tid in marks}
    for value in deflated.values(): value.setflags(write=False)
    profile = aggregate_exposures(deflate_marks(raw_cube,numeraire), assoc)
    credit, csa_hash = _source_credit(assembly, ore_xml, set(assignments.values()), counterparties, dates)
    adjustments = {ns:compute_cva_dva(item,CreditInputs(dates,survival,(1.,)*len(dates),curve.recovery,
        1.,identity.day_counter,curve.source_digest)) for ns,item in profile.items() for curve,survival in (credit[ns],)}
    complete = tuple(ns for ns in raw_profiles if all(tid in assignments for tid, assigned in all_assignments.items() if assigned == ns))
    hashes = dict(assembly.source_sha256) | dict(run.calibrated_run.generated_paths.source_sha256) | {"csaFile":csa_hash}
    return ObservationExerciseExposure(dates, MappingProxyType(marks), MappingProxyType(deflated), MappingProxyType(exercises),
        MappingProxyType(raw_profiles), MappingProxyType(adjustments), complete, MappingProxyType(exclusions),numeraire,MappingProxyType(hashes), MappingProxyType(trade_models))
