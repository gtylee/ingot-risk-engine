"""Source-selected pricing-market NPV and contractual cashflow reports.

Today's-market pricing must not use the simulation t0 mark: ScenarioSimMarket
samples its source curves onto a distinct tenor grid. The numerical option
solver is shared with the observation route, but calibrated independently on
the original pricing-market discount and projection curves.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import _calendar
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_fixed_ibor_underlying
from ingot.adapters.product_inputs.ore_bermudan_observation_terms import (
    historical_bermudan_payments, native_observation_rollback_terms,
)
from ingot.adapters.product_inputs.ore_physical_exercise import (
    resolve_ore_american_exercise_trade, resolve_ore_cash_exercise_trade,
    resolve_ore_physical_exercise_trade,
)
from ingot.adapters.report_inputs.exposure_exercise_cashflows import (
    exercise_coupon_rows, exercise_premium_row, historical_payment_row,
)
from ingot.adapters.scenario_inputs.american_trade_calibration import fit_trade_american
from ingot.adapters.scenario_inputs.trade_coterminal_calibration import fit_trade_bermudan
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index
from ingot.lifecycle.exercise import ExerciseSettlement, ExerciseStyle, SettlementMethod
from ingot.products.bermudan_swaption import _schedules
from ingot.products.multileg_swaption import MultiLegSwaptionSpec, OptionLeg, price_multileg_swaption
from ingot.products.swap_leg_builder import build_nonstandard_swap, option_underlying_payer
from ingot.reports.additional_result_schema import NativeAdditionalResult, NativeAdditionalResultSet
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.scenario_pricing.lgm_option_rollback import price_lgm_option_on_curves
from ingot.scenario_pricing.ore_observation_exercise import compile_observation_swap_flows


@dataclass(frozen=True, slots=True)
class PricingMarketExerciseReports:
    npv: tuple[OreNpvReportRow,...]
    cashflows: tuple[OreCashflowReportRow,...]
    additional_results: tuple[NativeAdditionalResultSet,...]
    excluded: Mapping[str,str]


@contextmanager
def _selected_fixing_history(index, source_name, fixings, asof):
    """Isolate caller QL history; source pricing cannot read unrelated fixings."""
    original = index.timeSeries()
    saved = tuple(zip(original.dates(), original.values()))
    selected = tuple((ql.Date.from_date(day), value) for (name,day),value in fixings.items()
                     if name == source_name and day <= asof
                     and index.isValidFixingDate(ql.Date.from_date(day)))
    try:
        index.clearFixings()
        if selected:
            index.addFixings([d for d,_ in selected], [v for _,v in selected], False)
        yield
    finally:
        index.clearFixings()
        if saved:
            index.addFixings([d for d,_ in saved], [v for _,v in saved], False)


def _price_swap(swap, payer, discount, asof):
    return sum(sign * float(flow.amount()) * float(discount.discount(flow.date()))
               for leg, sign in ((swap.fixedLeg(), -1. if payer else 1.),
                                 (swap.floatingLeg(), 1. if payer else -1.))
               for flow in leg if flow.date() > asof)


def _option_terms(trade, asof, resolver):
    style = trade.findtext("./SwaptionData/OptionData/Style")
    settle = trade.findtext("./SwaptionData/OptionData/Settlement") or "Cash"
    resolve = (resolve_ore_american_exercise_trade if style == "American" else
               resolve_ore_cash_exercise_trade if trade.findtext("TradeType") == "Swaption"
               and settle in {"Cash","C"} else resolve_ore_physical_exercise_trade)
    history = trade.find("./SwaptionData/OptionData/ExerciseData")
    extra = {"allow_historical": True} if history is not None and style != "American" else {}
    item = resolve(trade, asof=asof, **resolver, **extra)
    if item.terms.historical_exercise is None:
        native_observation_rollback_terms(item, calendar_resolver=_calendar)
    return item


def _price_recorded_bermudan(item, underlying, *, order, asof, discount):
    terms = item.terms
    currency = item.underlying.currency
    matched = terms.historical_exercise.matched_exercise_date
    maturity = max(asof, matched)
    rows = ()
    next_leg = 0
    if terms.settlement is ExerciseSettlement.PHYSICAL:
        next_leg = len(order)
        rows = exercise_coupon_rows(
            trade_id=item.trade_id, trade_type="Swaption", leg_order=order, swap=underlying,
            payer=item.underlying.payer, position=1. if item.long else -1., asof=asof,
            currency=currency, base_currency=currency, discount=discount, first_notice=matched,
        )
        maturity = max((maturity, *(row.payment_date for row in rows)))
    npv = sum(row.present_value for row in rows)
    for kind, pay_date, signed_amount in historical_bermudan_payments(item, calendar_resolver=_calendar):
        maturity = max(maturity, pay_date)
        payment = historical_payment_row(
            trade_id=item.trade_id, trade_type="Swaption", kind=kind, leg_no=next_leg,
            pay_date=pay_date, signed_amount=signed_amount, currency=currency,
            asof=asof, discount=discount, position=1. if item.long else -1.,
        )
        rows += payment
        if payment:
            npv += signed_amount * payment[0].discount_factor
        next_leg += 1
    return maturity, npv, rows


def _price_trade(trade, assembly, fixings):
    asof = assembly.asof
    qasof = ql.Date.from_date(asof)
    base = assembly.report_request.base_currency
    role = assembly.roles["pricing"]
    tid, kind = trade.get("id",""),trade.findtext("TradeType")
    cp = trade.findtext("./Envelope/CounterParty")
    net = trade.findtext("./Envelope/NettingSetId")
    if not tid or not cp or not net:
        raise ValueError("deterministic exercise report requires source identities")
    if kind not in {"Swap", "Swaption", "CallableSwap"}:
        raise ValueError("unsupported deterministic exercise product")
    extras = trade.find("./Envelope/AdditionalFields")
    if extras is not None and len(extras):
        raise ValueError("unrepresented exercise pricing envelope override")
    data = trade.find(kind+"Data")
    if data is None:
        raise ValueError("missing source product data")
    order = tuple(leg.findtext("LegType") for leg in data.findall("LegData"))
    resolver = dict(calendar_resolver=_calendar, day_counter_resolver=day_counter,
                    index_resolver=make_index)
    if kind == "Swap":
        engine = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
        engines = engine.findall("./Product[@type='Swap']")
        if (len(engines) != 1 or engines[0].findtext("Model") != "DiscountedCashflows"
                or engines[0].findtext("Engine") != "DiscountingSwapEngine"):
            raise ValueError("pricing-market swaps require configured discounting engine")
        if any(node.tag != "LegData" for node in data):
            raise ValueError("only represented fixed/Ibor swap legs are supported")
        item = None
        u = resolve_fixed_ibor_underlying(data, **resolver)
    elif kind in {"Swaption","CallableSwap"}:
        item = _option_terms(trade, asof, resolver)
        u = item.underlying
    else:
        raise ValueError("unsupported deterministic exercise product")
    currency, index_name = u.currency, u.projection_index_id
    if currency != base:
        raise ValueError("deterministic exercise report requires domestic base currency")
    discount, projection = role.discount_curves[currency], role.index_curves[index_name]
    if discount.referenceDate() != qasof or projection.referenceDate() != qasof:
        raise ValueError("selected pricing curve reference differs from valuation")
    if len(set((*u.fixed_notionals,*u.floating_notionals))) != 1:
        raise ValueError("notional reporting for unequal/amortizing exercise legs is unsupported")
    notional = float(u.fixed_notionals[0])
    index = make_index(index_name, forwarding_curve=projection)
    u = replace(u, index=index)
    if item is not None:
        item = replace(item, underlying=u)
    fixed, floating = _schedules(u, allow_resolved=True)
    live = build_nonstandard_swap(u,fixed,floating,payer=u.payer)
    maturity = max(flow.date().to_date() for leg in (live.fixedLeg(),live.floatingLeg()) for flow in leg)
    additional = ()
    if item is not None and item.terms.historical_exercise is not None:
        with _selected_fixing_history(index,index_name,fixings,asof):
            maturity, npv, rows = _price_recorded_bermudan(
                item, live, order=order, asof=asof, discount=discount,
            )
        return OreNpvReportRow(tid,kind,maturity,_maturity_time(asof,maturity),npv,currency,
            npv,base,notional,currency,notional,net,cp), rows, additional
    with _selected_fixing_history(index,index_name,fixings,asof):
        npv = _price_swap(live,u.payer,discount,qasof) if item is None or item.callable_swap else 0.
        if item is None or item.callable_swap:
            rows = exercise_coupon_rows(trade_id=tid,trade_type=kind,leg_order=order,
                swap=live,payer=u.payer,position=1.,asof=asof,currency=currency,
                base_currency=base,discount=discount)
        else:
            rows = ()
        if item is not None:
            payer = option_underlying_payer(u.payer,long=item.long,
                           reverse_legs_for_long=u.reverse_option_legs_for_long)
            option_swap = build_nonstandard_swap(u,fixed,floating,payer=payer)
            notices = item.terms.notice_dates
            position = 1. if item.long else -1.
            if item.terms.style == ExerciseStyle.EUROPEAN:
                engine = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
                engines = engine.findall("./Product[@type='EuropeanSwaption']")
                if (len(engines)!=1 or engines[0].findtext("Model")!="BlackBachelier"
                        or engines[0].findtext("Engine")!="BlackBachelierSwaptionEngine"):
                    raise ValueError("pricing-market European option requires configured Bachelier engine")
                selected = role.selector.objects["SwaptionVolatilities"].values[currency]
                surface = assembly.ccs_calibration_market.swaption_surfaces[selected].surface
                if surface.volatilityType() != ql.Normal:
                    raise ValueError("pricing market needs selected normal swaption volatility")
                settle = (ql.Settlement.Cash if item.terms.settlement == ExerciseSettlement.CASH
                          else ql.Settlement.Physical)
                methods = {SettlementMethod.PHYSICAL_OTC: ql.Settlement.PhysicalOTC,
                    SettlementMethod.PAR_YIELD_CURVE: ql.Settlement.ParYieldCurve,
                    SettlementMethod.COLLATERALIZED_CASH_PRICE: ql.Settlement.CollateralizedCashPrice}
                value = price_multileg_swaption(MultiLegSwaptionSpec(
                    qasof, ql.Date.from_date(notices[0]),
                    (OptionLeg(tuple(option_swap.fixedLeg()),payer),
                     OptionLeg(tuple(option_swap.floatingLeg()),not payer)),
                    ql.YieldTermStructureHandle(discount),surface,settle,
                    methods[item.terms.settlement_method],position))
                npv += value.option_pv
                additional = (NativeAdditionalResultSet(tid, {},
                    {key:NativeAdditionalResult("double", val)
                     for key,val in value.additional_results.items()}, multiplier=1.),)
            else:
                flows = compile_observation_swap_flows(u,tid,payer=payer)
                if item.terms.style == ExerciseStyle.AMERICAN:
                    fit, steps = fit_trade_american(assembly,None,item,maturity,market_role="pricing")
                elif item.terms.style == ExerciseStyle.BERMUDAN:
                    fit = fit_trade_bermudan(assembly,None,item,maturity,market_role="pricing")
                    steps = None
                else:
                    raise ValueError("unsupported numerical exercise style")
                rollback_terms = native_observation_rollback_terms(item, calendar_resolver=_calendar)
                npv += position * price_lgm_option_on_curves(asof=asof,flows=flows,index=index,
                    discount_curve=discount,projection_curve=projection,observed_fixings=fixings,
                    notices=notices,solver=fit.solver,model_clock=fit.clock,american_steps_per_year=steps,
                    **rollback_terms)
            if not item.callable_swap:
                rows = exercise_coupon_rows(trade_id=tid,trade_type=kind,leg_order=order,
                    swap=option_swap,payer=payer,position=position,asof=asof,currency=currency,
                    base_currency=base,discount=discount,first_notice=notices[0])
            premium = exercise_premium_row(trade_id=tid,trade_type=kind,pay_date=item.premium_date,
                signed_amount=item.signed_premium,currency=currency,base_currency=base,
                discount=discount,asof=asof)
            rows += premium
            if premium:
                npv += item.signed_premium * premium[0].discount_factor
                additional += (NativeAdditionalResultSet(
                    f"_{tid}_1", {}, {
                        "premiumAmount": NativeAdditionalResult("double", abs(item.signed_premium)),
                        "premiumDate": NativeAdditionalResult("date", item.premium_date),
                        "premiumDiscountFactor": NativeAdditionalResult("double", premium[0].discount_factor),
                    }, multiplier=-position),)
            if item.terms.settlement == ExerciseSettlement.CASH:
                maturity = item.terms.option_payment_dates[-1]
            if item.premium_date is not None:
                maturity = max(maturity,item.premium_date)
    return OreNpvReportRow(tid,kind,maturity,_maturity_time(asof,maturity),npv,currency,
        npv,base,notional,currency,notional,net,cp), rows, additional


def build_pricing_market_exercise_reports(assembly) -> PricingMarketExerciseReports:
    """Resolve ordinary pricing-market reports independently of the scenario cube."""
    assembly.assert_sources_unchanged()
    validate_standard_index_conventions(assembly, lane="exercise lane")
    portfolio = assembly.source_files["portfolioFile"].read_bytes()
    fixing_bytes = assembly.source_files["fixingDataFile"].read_bytes()
    if (sha256(portfolio).hexdigest() != assembly.source_sha256["portfolioFile"]
            or sha256(fixing_bytes).hexdigest() != assembly.source_sha256["fixingDataFile"]):
        raise ValueError("exercise ordinary report source changed")
    trades = ET.fromstring(portfolio).findall("Trade")
    ids = [trade.get("id","") for trade in trades]
    if not trades or len(set(ids)) != len(ids) or any(not tid for tid in ids):
        raise ValueError("source exercise portfolio has missing or duplicate identities")
    fixings = load_exposure_fixings(assembly)
    npv, flows, additional, excluded = [], [], [], {}
    with source_curve_ql_state(assembly.asof,at_par_coupons=True):
        for trade in sorted(trades,key=lambda trade:trade.get("id")):
            try:
                price, rows, addenda = _price_trade(trade,assembly,fixings)
                npv.append(price); flows.extend(rows); additional.extend(addenda)
            except (ValueError,RuntimeError,ArithmeticError,KeyError) as exc:
                excluded[trade.get("id")] = str(exc)
    assembly.assert_sources_unchanged()
    return PricingMarketExerciseReports(tuple(npv),tuple(flows),tuple(additional),
                                        MappingProxyType(excluded))
