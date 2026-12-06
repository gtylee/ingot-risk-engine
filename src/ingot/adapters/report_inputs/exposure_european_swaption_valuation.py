"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
from datetime import date
import QuantLib as ql
from ingot.adapters.report_inputs.exposure_european_swaption_cashflows import _cashflow_rows
from ingot.products.multileg_swaption import (
    MultiLegSwaptionSpec, OptionLeg, price_multileg_swaption,
)
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import (
    _business_day_convention, _day_counter, _py_date, _ql_date, _schedule,
)
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract, EuropeanSwaptionPrice, ExposureEuropeanSwaptionError

def _price_contract(
    contract: EuropeanSwaptionContract,
    *,
    asof: date,
    discount: ql.YieldTermStructureHandle,
    projection: ql.YieldTermStructureHandle,
    volatility: ql.SwaptionVolatilityMatrix,
) -> EuropeanSwaptionPrice:
    """Resolve source legs, then delegate ORE multi-leg valuation to products."""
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
    if contract.fixed_payer == contract.floating_payer:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} must have opposite fixed and floating payer flags"
        )
    settlement_types = {"Physical": ql.Settlement.Physical, "Cash": ql.Settlement.Cash}
    settlement_methods = {
        "PhysicalOTC": ql.Settlement.PhysicalOTC,
        "ParYieldCurve": ql.Settlement.ParYieldCurve,
        "CollateralizedCashPrice": ql.Settlement.CollateralizedCashPrice,
    }
    try:
        settlement_type = settlement_types[contract.settlement]
        settlement_method = settlement_methods[contract.settlement_method]
    except KeyError as exc:
        raise ExposureEuropeanSwaptionError("unsupported source swaption settlement") from exc
    asof_ql = _ql_date(asof)
    try:
        price = price_multileg_swaption(MultiLegSwaptionSpec(
            asof=asof_ql,
            exercise_date=_ql_date(contract.exercise_date),
            legs=(
                OptionLeg(tuple(fixed_leg), contract.fixed_payer),
                OptionLeg(tuple(floating_leg), contract.floating_payer),
            ),
            discount_curve=discount,
            volatility=volatility,
            settlement_type=settlement_type,
            settlement_method=settlement_method,
            position=contract.position_sign,
            premium_amount=contract.premium_amount,
            premium_pay_date=(
                _ql_date(contract.premium_pay_date)
                if contract.premium_pay_date is not None else None
            ),
        ))
    except (RuntimeError, ValueError) as exc:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} multi-leg valuation failed: {exc}"
        ) from exc
    expected_fixed_bps_sign = -1.0 if contract.fixed_payer else 1.0
    if price.additional_results["fixedBps"] * expected_fixed_bps_sign <= 0:
        raise ExposureEuropeanSwaptionError(
            f"{contract.trade_id} fixed-leg sign does not match its source swap direction"
        )
    if contract.settlement == "Physical":
        maturity = max(_py_date(fixed_leg[-1].date()), _py_date(floating_leg[-1].date()))
    else:
        maturity = max(contract.exercise_date, contract.premium_pay_date or contract.exercise_date)
    rows = _cashflow_rows(contract, asof_ql, discount, fixed_leg, floating_leg)
    return EuropeanSwaptionPrice(
        contract.trade_id, price.option_pv, price.premium_pv, price.total_pv,
        contract.currency, maturity, price.forward, price.strike, price.std_dev,
        price.annuity, price.underlying_npv, price.additional_results, rows,
    )
