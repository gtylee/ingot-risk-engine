"""Build source-configured ORE observation-grid exercise valuations."""
from __future__ import annotations

from dataclasses import replace

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_bermudan_observation_terms import (
    historical_bermudan_payments, native_observation_rollback_terms,
)
from ingot.adapters.scenario_inputs.american_trade_calibration import fit_trade_american
from ingot.adapters.product_inputs.ore_physical_exercise import (
    resolve_ore_american_exercise_trade, resolve_ore_cash_exercise_trade, resolve_ore_physical_exercise_trade,
)
from ingot.adapters.scenario_inputs.exposure_exercise_credit import (
    bind_exercise_csa_source,
)
from ingot.adapters.scenario_inputs.trade_coterminal_calibration import fit_trade_bermudan
from ingot.scenario_pricing.lgm_option_rollback import (BermudanOvernightCouponBinding,
    native_lgm_option_continuation)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    ExposureLinearCalibratedRun, build_exposure_linear_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_observation_exercise_results import assemble_observation_exercise_result
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.lifecycle.exercise import ExerciseSettlement, ExerciseStyle, SettlementMethod
from ingot.products.multileg_swaption import _year_month_length
from ingot.products.swap_leg_builder import option_underlying_payer
from ingot.scenario_pricing.ore_cash_swaption import (
    apply_cash_observation_exercise, cash_european_continuation, cash_par_yield_annuity_paths,
)
from ingot.scenario_pricing.lgm_swap_paths import (build_lgm_swap_path_bindings,
    price_lgm_swap_path_marks, _iter_term_path_contributions)
from ingot.scenario_pricing.ore_observation_exercise import (
    apply_observation_exercise, compile_observation_swap_flows, fixed_annuity_paths,
    compile_observation_swap_overnight_coupons, mark_observation_overnight_coupons,
    normal_option_continuation, rolled_normal_stddev)


from ingot.adapters.scenario_inputs.exposure_observation_exercise import (
    ObservationExerciseExposure, _qdate, _require_simple_compounded_overnight, _volatility_inputs,
)

def build_observation_exercise_exposure(ore_xml: str | Path, *, path_count: int | None = None) -> ObservationExerciseExposure:
    """Reprice represented physical and immediate-cash exercise at native observations."""
    run = build_exposure_linear_calibrated_run(ore_xml, path_count=path_count)
    return build_observation_exercise_exposure_from_run(run)


def build_observation_exercise_exposure_from_run(
    run: ExposureLinearCalibratedRun, trade_ids: tuple[str, ...] | None = None,
) -> ObservationExerciseExposure:
    """Build exercise marks from a caller-prepared run for selected source trades.

    Standalone reports pass the complete source portfolio. Mixed reports pass
    only the exercise partition, reusing its calibrated market and paths.
    """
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
    source_ids = tuple(node.get("id", "").strip() for node in root.findall("./Trade"))
    if trade_ids is None:
        selected_ids = set(source_ids)
    else:
        if not trade_ids or len(set(trade_ids)) != len(trade_ids):
            raise ValueError("exercise partition requires unique selected source trade IDs")
        if not set(trade_ids) <= set(source_ids):
            raise ValueError("exercise partition contains IDs outside the source portfolio")
        selected_ids = set(trade_ids)
        if any((node.get("id", "").strip() in selected_ids
                and node.findtext("./Envelope/NettingSetId") in csa.active_netting_sets)
               for node in root.findall("./Trade")):
            raise ValueError("active exercise CSA requires the complete source portfolio, not a selected partition")
    xva_params = assembly.report_request.active_by_name["xva"].parameters
    if (xva_params.get("baseCurrency") != currency
            or xva_params.get("allocationMethod", "None") != "None"
            or any(xva_params.get(key) for key in ("dvaName", "fvaBorrowingCurve", "fvaLendingCurve"))
            or any(xva_params.get(key, "N") != "N" for key in
                   ("dva", "fva", "colva", "mva", "kva", "dynamicCredit"))):
        raise ValueError("observation exercise report supports only unallocated unilateral CVA")
    quantile = float(xva_params.get("quantile", "0.95"))
    fixings = load_exposure_fixings(assembly)
    resolver = dict(calendar_resolver=_calendar, day_counter_resolver=day_counter, index_resolver=make_index)
    live, options, flow_map, overnight_map, assignments, counterparties, exclusions, all_assignments = {}, {}, {}, {}, {}, {}, {}, {}
    indices, fixing_days, recorded = {}, {}, {}

    def compile(u, key, *, payer, cutoff=None, previous=False, historical=False):
        if u.currency != currency or u.projection_index_id not in market.projection_curves:
            raise ValueError("observation exercise requires selected domestic named index curves")
        flows = compile_observation_swap_flows(u, key, payer=payer, cutoff=cutoff, retain_previous=previous)
        if not historical and (not flows or {flow.leg_no for flow in flows} != {0, 1}):
            raise ValueError("both fixed/Ibor legs must be present in residual source swap")
        indices[u.projection_index_id] = u.index
        fixing_days[(key, 1)] = int(u.index.fixingDays())
        flow_map[key] = flows
        if flows and isinstance(u.index, ql.OvernightIndex):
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
        if tid not in selected_ids:
            continue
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
                kwargs = {} if american else {"allow_historical": True}
                item = resolver_fn(trade, asof=asof, **resolver, **kwargs)
                history = item.terms.historical_exercise
                if history is not None:
                    u = item.underlying
                    if u.currency != currency or isinstance(u.index, ql.OvernightIndex):
                        raise ValueError("recorded exercise scenario lane requires domestic fixed/Ibor legs")
                    payments = historical_bermudan_payments(item, calendar_resolver=_calendar)
                    settlement_key = None
                    if item.terms.settlement is ExerciseSettlement.PHYSICAL:
                        settlement_key = compile(u, tid, payer=u.payer if item.long else not u.payer,
                            cutoff=history.matched_exercise_date, historical=True)
                    recorded[tid] = (history, settlement_key, payments)
                    assignments[tid] = ns
                    continue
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
    if not options and not recorded:
        raise ValueError(f"no supported observation exercise source trades: {exclusions}")
    # Report identities are contract IDs; internal synthetic residual IDs
    # must be distinct from all source trade IDs.
    if any(key in all_assignments for tid, (_, option, residuals) in options.items()
           for key in (option, *residuals)):
        raise ValueError("internal observation residual identity collides with source trade ID")
    physical_keys = {
        key: tid for tid, (_, key, _) in recorded.items()
        if key is not None and assignments[tid] in csa.active_netting_sets
    }
    if physical_keys:
        grid = run.calibrated_run.generated_paths.closeout_grid
        if grid is None or grid.mode != "ActualDate":
            raise ValueError("active recorded physical CSA requires ActualDate scenario updates")
        # Native ActualDate applies FixingManager on auxiliary closeout days
        # as well as default dates. Keep the ordinary/shared market unchanged.
        market = replace(market, fixing_update_dates=dates)
        if any(flow.fixing_date is not None and flow.fixing_date >= asof and flow.fixing_date not in dates
               for key in physical_keys for flow in flow_map[key] if flow.pay_date > asof):
            raise ValueError("recorded physical CSA requires exact fixing rows for every surviving coupon")
    all_flows = tuple(flow for flows in flow_map.values() for flow in flows)
    live_indices = {flow.index for flow in all_flows if flow.index and flow.pay_date > asof}
    active_legs = {(flow.trade_id,flow.leg_no) for flow in all_flows if flow.index and flow.pay_date > asof}
    bound = build_lgm_swap_path_bindings(all_flows, market,
        ibor_indices={key:indices[key] for key in live_indices},
        fixing_days_by_leg={key:fixing_days[key] for key in active_legs},
        observed_fixings=fixings) if all_flows else None
    physical_paid = {tid: {} for tid in physical_keys.values()}

    def capture_physical_payment(flow, amount):
        if flow.trade_id not in physical_keys:
            return
        leg = (flow.leg_no, flow.cashflow_no)
        paid = physical_paid[physical_keys[flow.trade_id]]
        if leg in paid:
            raise ValueError("recorded physical coupon captured more than once")
        paid[leg] = (flow.pay_date, tuple(float(value) for value in np.broadcast_to(
            amount, (len(market.paths.path_ids),))))

    physical_payments = {}
    underlying_marks = ({key:np.array(value,copy=True)
                         for key,value in price_lgm_swap_path_marks(
                             bound, capture_payment=capture_physical_payment if physical_keys else None,
                             capture_realized_backfill=bool(physical_keys)
                         ).marks.items()}
                        if bound is not None else {})
    for key, tid in physical_keys.items():
        paid = physical_paid[tid]
        expected = {(f.leg_no, f.cashflow_no) for f in flow_map[key] if f.pay_date > asof}
        if set(paid) != expected:
            raise ValueError("recorded physical CSA requires every surviving coupon to be realised before payment")
        physical_payments[tid] = tuple(
            (f"coupon/{leg}/{number}", day, amounts)
            for (leg, number), (day, amounts) in sorted(paid.items())
        ) + tuple((kind, day, (amount,) * len(market.paths.path_ids))
                  for kind, day, amount in recorded[tid][2] if day > asof)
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
    historical_maturities = {}
    if options:
        vol_surface, decay = _volatility_inputs(assembly, currency)
    count = len(market.paths.path_ids)
    for tid in assignments:
        value = np.zeros((len(dates), count), dtype=float)
        if tid in live:
            value += underlying_marks[live[tid]]
        if tid in recorded:
            history, settlement_key, payments = recorded[tid]
            if settlement_key in underlying_marks:
                value += underlying_marks[settlement_key]
            for _, payment, signed_amount in payments:
                for row, day in enumerate(dates):
                    if day < payment:
                        value[row] += market.cashflow_mark(currency, signed_amount, day, payment)
            historical_maturities[tid] = max(
                asof, history.matched_exercise_date,
                *(f.pay_date for f in flow_map.get(settlement_key, ())),
                *(payment for _, payment, _ in payments),
            )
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
    return assemble_observation_exercise_result(
        run=run, csa=csa, quantile=quantile, marks=marks, exercises=exercises,
        trade_models=trade_models, flow_map=flow_map, assignments=assignments,
        options=options, live=live, all_assignments=all_assignments,
        counterparties=counterparties, exclusions=exclusions, historical_maturities=historical_maturities,
        recorded_physical_payments=physical_payments,
        recorded_cash_payments={tid: payments for tid, (_, key, payments) in recorded.items() if key is None},
    )
