"""Source-configured ORE observation-grid exercise diagnostics.

This route retains the native ordered stream and implements next-observation
exercise with native fixing backfills and scenario normal volatility decay.
The exact contractual-date independent policy remains separately available.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_bermudan_observation_terms import (
    native_observation_rollback_terms, native_wrapper_has_noncontractual_delivery,
)
from ingot.adapters.scenario_inputs.american_trade_calibration import fit_trade_american
from ingot.adapters.product_inputs.ore_physical_exercise import (
    resolve_ore_american_exercise_trade, resolve_ore_cash_exercise_trade, resolve_ore_physical_exercise_trade,
)
from ingot.adapters.scenario_inputs.exposure_exercise_credit import (
    ExerciseCsaSource, bind_exercise_csa_source, resolve_exercise_credit,
)
from ingot.adapters.scenario_inputs.trade_coterminal_calibration import TradeCoterminalCalibration, fit_trade_bermudan
from ingot.scenario_pricing.lgm_option_rollback import (BermudanOvernightCouponBinding,
    native_lgm_option_continuation)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    ExposureLinearCalibratedRun, build_exposure_linear_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_product_closeout import _mark_cube
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.exposure import (CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube, ExposureProfiles, NettingAssignments, NumerairePaths,
    XvaResult, aggregate_exposures, aggregate_raw_exposures, compute_cva_dva, deflate_marks,
    numeraire_paths_from_date_path)
from ingot.lifecycle.exercise import ExerciseSettlement, ExerciseStyle, SettlementMethod
from ingot.products.multileg_swaption import _year_month_length
from ingot.products.swap_leg_builder import option_underlying_payer
from ingot.scenario_pricing.ore_cash_swaption import (
    apply_cash_observation_exercise, cash_european_continuation, cash_par_yield_annuity_paths,
)
from ingot.scenario_pricing.lgm_swap_paths import (build_lgm_swap_path_bindings,
    price_lgm_swap_path_marks, _iter_term_path_contributions)
from ingot.scenario_pricing.ore_observation_exercise import (ObservationExerciseMarks,
    apply_observation_exercise, compile_observation_swap_flows, fixed_annuity_paths,
    compile_observation_swap_overnight_coupons, mark_observation_overnight_coupons,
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
    option_calibrations: Mapping[str, TradeCoterminalCalibration]
    assignments: NettingAssignments
    source_netting_sets: tuple[str, ...]
    stored_discounted_cube: DiscountedMarkCube
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    credit_by_netting_set: Mapping[str, CreditInputs]
    maturity_by_trade: Mapping[str, date]
    discount_factors: tuple[float, ...]
    discount_reference: str
    source: ExposureLinearCalibratedRun
    csa_source: ExerciseCsaSource
    native_wrapper_noncontractual_trades: tuple[str,...] = ()
    scope: str = "native_observation_physical_and_immediate_cash_exercise_and_linear_marks"


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _require_simple_compounded_overnight(floating_data):
    """Reject ORE ON features outside the native-backed Bermudan slice."""
    averaged=(floating_data.findtext("IsAveraged") or "false").strip().lower()
    include_spread=(floating_data.findtext("IncludeSpread") or "false").strip().lower()
    lookback=(floating_data.findtext("Lookback") or "0D").strip().upper()
    cutoff=(floating_data.findtext("RateCutoff") or "0").strip()
    in_arrears=(floating_data.findtext("IsInArrears") or "true").strip().lower()
    if (averaged not in {"false","0","no"} or include_spread not in {"false","0","no"}
            or lookback not in {"0D","0 DAYS","0 DAY"} or cutoff not in {"0",""}
            or in_arrears not in {"true","1","yes"}
            or floating_data.findall("Caps/Cap") or floating_data.findall("Floors/Floor")
            or (floating_data.findtext("LastRecentPeriod") or "").strip()
            or (floating_data.findtext("LastRecentPeriodCalendar") or "").strip()):
        raise ValueError("Bermudan ON supports only uncapped simple compounding without lookback or cutoff")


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
    """Reprice represented physical and immediate-cash exercise at native observations."""
    run = build_exposure_linear_calibrated_run(ore_xml, path_count=path_count)
    assembly, market = run.assembly, run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    csa = bind_exercise_csa_source(assembly)
    asof, currency = assembly.asof, market.measure_currency
    dates = market.paths.grid.calendar_dates
    files = assembly.source_files
    raw = files["portfolioFile"].read_bytes()
    if sha256(raw).hexdigest() != assembly.source_sha256["portfolioFile"]:
        raise ValueError("selected exercise portfolio source changed")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise ValueError("observation exercise source requires Portfolio")
    xva_params = assembly.report_request.active_by_name["xva"].parameters
    if (xva_params.get("baseCurrency") != currency
            or xva_params.get("allocationMethod", "None") != "None"
            or any(xva_params.get(key) for key in ("dvaName", "fvaBorrowingCurve", "fvaLendingCurve"))
            or any(xva_params.get(key, "N") != "N" for key in
                   ("dva", "fva", "colva", "mva", "kva", "dynamicCredit"))):
        raise ValueError("observation exercise report supports only unallocated unilateral CVA")
    quantile = float(xva_params.get("quantile", "0.95"))
    vol_surface, decay = _volatility_inputs(assembly, currency)
    fixings = load_exposure_fixings(assembly)
    resolver = dict(calendar_resolver=_calendar, day_counter_resolver=day_counter, index_resolver=make_index)
    live, options, flow_map, overnight_map, assignments, counterparties, exclusions, all_assignments = {}, {}, {}, {}, {}, {}, {}, {}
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
        if isinstance(u.index, ql.OvernightIndex):
            source_trade=max((node for node in root.findall("./Trade")
                              if key==node.get("id") or key.startswith(node.get("id","")+"/")),
                             key=lambda node:len(node.get("id", "")),default=None)
            source_data=(source_trade.find("./SwaptionData") if source_trade is not None else None)
            if source_data is None:
                raise ValueError("Bermudan compounded ON binding is scoped to source swaptions")
            floating_data=None
            if source_data is not None:
                floating_leg=next((node for node in source_data.findall("./LegData")
                                   if node.findtext("LegType")=="Floating"),None)
                floating_data=(floating_leg.find("FloatingLegData") if floating_leg is not None else None)
            if floating_data is None:
                raise ValueError("Bermudan compounded ON requires explicit FloatingLegData")
            _require_simple_compounded_overnight(floating_data)
            overnight_map[key] = BermudanOvernightCouponBinding(
                compile_observation_swap_overnight_coupons(u,
                    tuple(flow for flow in flows if flow.leg_no == 1),trade_id=key),
                u.index, u.projection_index_id, fixings, market.paths.identity)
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
                settlement = (trade.findtext("./SwaptionData/OptionData/Settlement") or "Cash").strip()
                american = kind == "Swaption" and (trade.findtext("./SwaptionData/OptionData/Style") or "").strip() == "American"
                resolver_fn = (resolve_ore_american_exercise_trade if american else resolve_ore_cash_exercise_trade
                    if kind == "Swaption" and settlement in {"Cash", "C"}
                    else resolve_ore_physical_exercise_trade)
                item = resolver_fn(trade, asof=asof, **resolver)
                native_observation_rollback_terms(item, calendar_resolver=_calendar)
                if item.terms.notice_period.unit != "D":
                    raise ValueError("native observation exercise requires explicit day-based notice lag")
                u = item.underlying
                payer = option_underlying_payer(u.payer, long=item.long,
                    reverse_legs_for_long=u.reverse_option_legs_for_long)
                notices = item.terms.notice_dates
                numerical = item.terms.style in {ExerciseStyle.BERMUDAN, ExerciseStyle.AMERICAN}
                key = compile(u, tid+"/option", payer=payer,
                              cutoff=None if numerical else notices[0])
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
                flow_map.pop(key,None); overnight_map.pop(key,None); fixing_days.pop((key,1),None)
    if not options:
        raise ValueError("no supported observation exercise source trades")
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
        observed_fixings=fixings)
    underlying_marks = {key:np.array(value,copy=True)
                        for key,value in price_lgm_swap_path_marks(bound).marks.items()}
    if overnight_map:
        on_ids={(coupon.trade_id,coupon.leg_no,coupon.cashflow_no)
                for binding in overnight_map.values() for coupon in binding.coupons}
        old_on={key:np.zeros((len(dates),len(market.paths.path_ids))) for key in overnight_map}
        for flow,row,mark in _iter_term_path_contributions(
                bound.cashflows,dates,market,bound.observed_fixings,bound.index_periods,
                bound.index_backfills,bound.asof_fixing_treatment):
            key=(flow.trade_id,flow.leg_no,flow.cashflow_no)
            if key in on_ids:
                old_on[flow.trade_id][row]+=mark
        all_on=tuple(coupon for binding in overnight_map.values() for coupon in binding.coupons)
        resolved_on=mark_observation_overnight_coupons(
            all_on,dates,market,fixings,indices)
        for key in overnight_map:
            underlying_marks[key]+=resolved_on[key]-old_on[key]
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
            if item.terms.style == ExerciseStyle.AMERICAN:
                fit, steps = fit_trade_american(assembly, market, item, max(flow.pay_date for flow in flows))
                trade_models[tid] = fit
                continuation = native_lgm_option_continuation(bindings=bound, trade_id=key,
                    notices=notices, solver=fit.solver, model_clock=fit.clock, american_steps_per_year=steps,
                    overnight_binding=overnight_map.get(key))
            elif item.terms.style == ExerciseStyle.BERMUDAN:
                # ORE NumericLgmMultiLegOptionEngine uses the same residual
                # swap continuation for cash and physical settlement. Delivery
                # semantics diverge only in OptionWrapper after exercise.
                fit = fit_trade_bermudan(assembly, market, item,
                                         max(flow.pay_date for flow in flows))
                trade_models[tid] = fit
                continuation = native_lgm_option_continuation(bindings=bound, trade_id=key,
                    notices=notices, solver=fit.solver, model_clock=fit.clock,
                    overnight_binding=overnight_map.get(key),
                    **native_observation_rollback_terms(item, calendar_resolver=_calendar))
            else:
                notice = notices[0]
                cash_settlement = item.terms.settlement == ExerciseSettlement.CASH
                length_end = max(flow.accrual_end if cash_settlement else flow.pay_date for flow in flows)
                length, _ = _year_month_length(_qdate(min(flow.accrual_start for flow in flows)),
                                               _qdate(length_end))
                annuity = fixed_annuity_paths(flows, market, until=notice)
                vol = tuple(rolled_normal_stddev(vol_surface, valuation=day, expiry=notice,
                            swap_length=length, decay_mode=decay) for day in dates)
                if cash_settlement:
                    cash_annuity = (cash_par_yield_annuity_paths(flows, market,
                                      fixed_day_counter=item.underlying.fixed_day_counter,
                                      underlying_marks=underlying_marks[key], physical_annuity=annuity,
                                      until=notice)
                        if item.terms.settlement_method == SettlementMethod.PAR_YIELD_CURVE else annuity)
                    continuation = cash_european_continuation(underlying_marks[key], annuity, cash_annuity, vol)
                else:
                    continuation = normal_option_continuation(underlying_marks[key], annuity, vol)
                continuation[np.asarray([day >= notice for day in dates])] = 0
            if item.terms.settlement == ExerciseSettlement.CASH:
                result = apply_cash_observation_exercise(dates=dates, notices=notices,
                            payment_dates=item.terms.option_payment_dates, continuation=continuation,
                            residual_marks=tuple(underlying_marks[residual] for residual in residuals),
                            long=item.long)
            else:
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
    ids = tuple(sorted(assignments))
    raw_cube = _mark_cube(ids, dates, marks, identity)
    assoc = NettingAssignments(ids, tuple(assignments[tid] for tid in ids))
    numeraire = numeraire_paths_from_date_path(dates, market.paths.numeraires[currency],
        clock_id=identity.day_counter, identity=identity)
    raw_profiles = aggregate_raw_exposures(raw_cube, assoc, quantile=quantile)
    deflated = {tid: marks[tid] / market.paths.numeraires[currency] for tid in marks}
    for value in deflated.values(): value.setflags(write=False)
    discounted_cube = deflate_marks(raw_cube, numeraire)
    profile = aggregate_exposures(discounted_cube, assoc, quantile=quantile)
    credit = resolve_exercise_credit(assembly, csa, set(assignments.values()), counterparties, dates)
    credits = {ns: CreditInputs(dates,survival,(1.,)*len(dates),curve.recovery,
        1.,identity.day_counter,curve.source_digest) for ns,(curve,survival) in credit.items()}
    adjustments = {ns:compute_cva_dva(item, credits[ns]) for ns,item in profile.items()}
    stored = replace(discounted_cube, values=np.asarray(discounted_cube.values, dtype=np.float32))
    stored_trade_profiles = aggregate_exposures(stored, NettingAssignments(ids, ids), quantile=quantile)
    stored_net_profiles = aggregate_exposures(stored, assoc, quantile=quantile)
    maturities = {}
    for tid in assignments:
        if tid in live:
            maturities[tid] = max(flow.pay_date for flow in flow_map[live[tid]])
        if tid in options:
            item, key, residuals = options[tid]
            if item.terms.settlement == ExerciseSettlement.CASH:
                maturity = item.terms.option_payment_dates[-1]
            else:
                maturity = max(flow.pay_date for residual in residuals for flow in flow_map[residual])
            maturities[tid] = max(maturity, maturities.get(tid, asof), item.premium_date or asof)
    price_selector = assembly.roles["pricing"].selector
    sim_selector = assembly.roles["simulation"].selector
    discount_ref = price_selector.objects["DiscountingCurves"].values.get(currency)
    if discount_ref != sim_selector.objects["DiscountingCurves"].values.get(currency):
        raise ValueError("observation report requires shared pricing/simulation discount curve")
    curve = assembly.available_curves.get(discount_ref)
    if curve is None:
        curve = assembly.ccs_calibration_market.curve_objects.get(discount_ref)
    if curve is None:
        raise ValueError("selected report discount curve was not assembled")
    factors = tuple(float(curve.discount(_qdate(day))) for day in dates)
    complete = tuple(ns for ns in raw_profiles if all(tid in assignments for tid, assigned in all_assignments.items() if assigned == ns))
    hashes = dict(assembly.source_sha256) | dict(run.calibrated_run.generated_paths.source_sha256) | {"csaFile":csa.sha256}
    assembly.assert_sources_unchanged()
    csa.assert_unchanged()
    native_wrapper_noncontractual = tuple(sorted(
        tid for tid,(item,_,_) in options.items()
        if tid in assignments and native_wrapper_has_noncontractual_delivery(item)
    ))
    return ObservationExerciseExposure(dates, MappingProxyType(marks), MappingProxyType(deflated), MappingProxyType(exercises),
        MappingProxyType(raw_profiles), MappingProxyType(adjustments), complete, MappingProxyType(exclusions),numeraire,MappingProxyType(hashes), MappingProxyType(trade_models),
        assoc, tuple(dict.fromkeys(all_assignments.values())), stored, MappingProxyType(stored_trade_profiles), MappingProxyType(stored_net_profiles),
        MappingProxyType(credits), MappingProxyType(maturities), factors, discount_ref, run, csa,
        native_wrapper_noncontractual_trades=native_wrapper_noncontractual)
