"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
import csv
import io
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import QuantLib as ql
from ingot.market_builders.exposure_assembly import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time
from ingot.adapters.report_inputs.exposure_european_swaption_cashflows import _cashflow_rows
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _business_day_convention, _day_counter, _py_date, _ql_date, _schedule, _source_swap_length
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, EuropeanSwaptionPrice, ExposureEuropeanSwaptionError

def _price_contract(
    contract: EuropeanSwaptionContract,
    *,
    asof: date,
    discount: ql.YieldTermStructureHandle,
    projection: ql.YieldTermStructureHandle,
    volatility: ql.SwaptionVolatilityMatrix,
) -> EuropeanSwaptionPrice:
    fixed_schedule = _schedule(contract.fixed_start, contract.fixed_end, contract.fixed_tenor,
                               contract.fixed_calendar, contract.fixed_convention, contract.fixed_rule)
    float_schedule = _schedule(contract.float_start, contract.float_end, contract.float_tenor,
                               contract.float_calendar, contract.float_convention, contract.float_rule)
    fixed_day_count = _day_counter(contract.fixed_day_counter)
    float_day_count = _day_counter(contract.float_day_counter)
    fixed_leg = ql.FixedRateLeg(
        fixed_schedule, fixed_day_count, [contract.notional], [contract.fixed_rate],
        _business_day_convention(contract.fixed_payment_convention),
    )
    index = ql.Euribor(ql.Period(contract.float_tenor), projection)
    floating_leg = ql.IborLeg(
        [contract.notional], float_schedule, index, float_day_count,
        _business_day_convention(contract.float_payment_convention),
        [], [1.0], [contract.float_spread],
        withIndexedCoupons=False,
    )
    fixed_sign = -1.0 if contract.fixed_payer else 1.0
    float_sign = -1.0 if contract.floating_payer else 1.0
    exercise = _ql_date(contract.exercise_date)
    asof_ql = _ql_date(asof)

    fixed_npv = fixed_bps = 0.0
    floating_npv = floating_bps = 0.0
    fixed_coupons: list[ql.Coupon] = []
    floating_coupons: list[ql.FloatingRateCoupon] = []
    for flow in fixed_leg:
        coupon = ql.as_coupon(flow)
        if flow.date() <= exercise:
            continue
        fixed_coupons.append(coupon)
        discount_factor = float(discount.discount(flow.date()))
        fixed_npv += fixed_sign * float(flow.amount()) * discount_factor
        fixed_bps += fixed_sign * float(coupon.nominal()) * float(coupon.accrualPeriod()) * discount_factor
    for flow in floating_leg:
        coupon = ql.as_floating_rate_coupon(flow)
        if flow.date() <= exercise:
            continue
        floating_coupons.append(coupon)
        discount_factor = float(discount.discount(flow.date()))
        floating_npv += float_sign * float(flow.amount()) * discount_factor
        floating_bps += float_sign * float(coupon.nominal()) * float(coupon.accrualPeriod()) * discount_factor
    if not fixed_coupons or not floating_coupons or abs(fixed_bps) <= 1e-16:
        raise ExposureEuropeanSwaptionError(f"{contract.trade_id} has no priced fixed and floating coupons")

    weighted_fixed_rate = fixed_npv / fixed_bps
    weighted_floating_spread = 0.0 if abs(floating_bps) <= 1e-16 else sum(
        float(coupon.spread()) * float(coupon.nominal()) * float(coupon.accrualPeriod())
        * float(discount.discount(coupon.date())) * float_sign
        for coupon in floating_coupons
    ) / floating_bps
    spread_correction = weighted_floating_spread * abs(floating_bps / fixed_bps)
    simple_cf_npv = 0.0
    simple_cf_correction = 0.0
    forward = -floating_npv / fixed_bps - spread_correction
    strike = weighted_fixed_rate - spread_correction + simple_cf_correction
    underlying_npv = fixed_npv + floating_npv + simple_cf_npv
    if contract.fixed_payer == contract.floating_payer:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} must have opposite fixed and floating payer flags"
        )
    underlying_is_payer = contract.fixed_payer
    expected_fixed_bps_sign = -1.0 if underlying_is_payer else 1.0
    if fixed_bps * expected_fixed_bps_sign <= 0:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} fixed-leg sign does not match its source swap direction"
        )
    first_accrual_start = min(c.accrualStartDate() for c in fixed_coupons)
    last_accrual_end = max(c.accrualEndDate() for c in floating_coupons)
    swap_length, swap_period = _source_swap_length(first_accrual_start, last_accrual_end)
    variance = float(volatility.blackVariance(exercise, swap_period, strike))
    time_to_expiry = float(volatility.timeFromReference(exercise))
    if variance < 0.0 or not math.isfinite(variance) or time_to_expiry <= 0:
        raise ExposureEuropeanSwaptionError(f"invalid variance or time for {contract.trade_id}")
    std_dev = math.sqrt(variance)
    option_type = ql.Option.Call if underlying_is_payer else ql.Option.Put
    if contract.settlement == "Physical":
        annuity = abs(fixed_bps)
    else:
        if 1.0 + forward <= 0:
            raise ExposureEuropeanSwaptionError("par-yield cash annuity requires 1 + forward > 0")
        par_rate = ql.InterestRate(forward, fixed_day_count, ql.Compounded, ql.Annual)
        par_annuity = sum(
            abs(float(c.nominal())) * float(c.accrualPeriod())
            * float(par_rate.discountFactor(min(first_accrual_start, c.date()), c.date()))
            for c in fixed_coupons
        )
        annuity = par_annuity * float(discount.discount(first_accrual_start))
    unsigned_option_pv = float(ql.bachelierBlackFormula(option_type, strike, forward, std_dev, annuity))
    option_pv = contract.position_sign * unsigned_option_pv
    premium_pv = 0.0
    if contract.premium_pay_date is not None and contract.premium_pay_date >= asof:
        premium_pv = (-contract.position_sign * contract.premium_amount
                      * float(discount.discount(_ql_date(contract.premium_pay_date))))
    npv = option_pv + premium_pv
    if contract.settlement == "Physical":
        maturity = max(_py_date(fixed_leg[-1].date()), _py_date(floating_leg[-1].date()))
    else:
        maturity = max(contract.exercise_date, contract.premium_pay_date or contract.exercise_date)

    # The pinned ORE source reports derivatives of its Bachelier price.  These
    # closed forms match its forward delta and normal-vol vega fields.
    d = 0.0 if std_dev == 0 else (forward - strike) / std_dev
    cdf_d = 0.5 * math.erfc(-d / math.sqrt(2.0))
    pdf_d = math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
    delta = annuity * (cdf_d if option_type == ql.Option.Call else cdf_d - 1.0)
    vega = math.sqrt(time_to_expiry) * annuity * pdf_d
    implied_vol = 0.0 if time_to_expiry <= 0 else std_dev / math.sqrt(time_to_expiry)
    instrument_results = {
        "spreadCorrection": spread_correction,
        "simpleCashflowCorrection": simple_cf_correction,
        "strike": strike,
        "atmForward": forward,
        "underlyingNPV": underlying_npv,
        "annuity": annuity,
        "timeToExpiry": time_to_expiry,
        "impliedVolatility": implied_vol,
        "swapLength": swap_length,
        "stdDev": std_dev,
        "delta": delta,
        "vega": vega,
        "fixedNpv": fixed_npv,
        "fixedBps": fixed_bps,
        "weightedFixedRate": weighted_fixed_rate,
        "floatingNpv": floating_npv,
        "floatingBps": floating_bps,
        "weightedFloatingSpread": weighted_floating_spread,
        "simpleCfNpv": simple_cf_npv,
        "underlyingNpv": underlying_npv,
    }
    premium_pv = float(premium_pv)
    rows = _cashflow_rows(contract, asof_ql, discount, fixed_leg, floating_leg)
    return EuropeanSwaptionPrice(
        contract.trade_id, option_pv, premium_pv, npv, contract.currency, maturity,
        forward, strike, std_dev, annuity, underlying_npv,
        instrument_results, rows,
    )
