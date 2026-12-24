"""Computed ORE-format rows for configured source-bound EUR swap pricing."""
from __future__ import annotations

from math import isfinite

from ingot.adapters.ore_swap_pricing import ConfiguredEurSwapPricingResult
from .ore_cashflow import OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report
from .ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from .ore_csv_schema import _maturity_time


def render_ore_swap_reports(result: ConfiguredEurSwapPricingResult, *,
                            delimiter: str = ",", na_string: str = "#N/A") -> dict[str, str]:
    if not isinstance(result, ConfiguredEurSwapPricingResult):
        raise TypeError("typed configured EUR swap pricing result required")
    request = result.request
    legs = {(leg.trade_id, leg.leg_number): leg for leg in request.legs}
    npvs = dict(result.npvs)
    npv_rows: list[OreNpvReportRow] = []
    for trade_id, cp, netting in request.counterparties:
        maturity = max(leg.terms.end for leg in request.legs if leg.trade_id == trade_id)
        notional = max(leg.terms.notional for leg in request.legs if leg.trade_id == trade_id)
        value = npvs[trade_id]
        npv_rows.append(OreNpvReportRow(
            trade_id=trade_id, trade_type="Swap", maturity=maturity,
            maturity_time=_maturity_time(request.asof, maturity), npv_local=value,
            npv_currency="EUR", npv_base=value, base_currency=request.base_currency,
            notional=notional, notional_currency="EUR", notional_base=notional,
            netting_set=netting, counterparty=cp,
        ))
    flow_rows: list[OreCashflowReportRow] = []
    for value in result.coupons:
        if value.settled:
            continue
        key = value.trade_id, value.leg_number
        leg = legs[key]
        accrual = value.accrual_fraction
        rate = value.coupon_rate
        fixing_date = value.fixing_date or (value.overnight_fixing_dates[-1]
                                            if value.overnight_fixing_dates else None)
        fixing_value = (value.fixing_value if value.fixing_value is not None else
                        rate - leg.terms.spread if fixing_date is not None else None)
        factor = value.discount_factor
        if accrual <= 0 or factor is None:
            raise ValueError("swap report requires computed coupon accrual and discount")
        if not isfinite(factor) or factor <= 0:
            raise ValueError("historical report discount factor is invalid")
        flow_rows.append(OreCashflowReportRow(
            trade_id=value.trade_id, trade_type="Swap",
            cashflow_no=value.coupon_number, leg_no=value.leg_number - 1,
            payment_date=value.payment_date, flow_type=value.flow_type,
            amount=value.signed_amount, currency="EUR", coupon=rate, accrual=accrual,
            accrual_start=value.accrual_start, accrual_end=value.accrual_end,
            accrued_amount=value.signed_accrued_amount, fixing_date=fixing_date,
            fixing_value=fixing_value, notional=value.notional,
            discount_factor=factor, present_value=value.signed_npv,
            fx_rate_local_to_base=1.0, present_value_base=value.signed_npv,
            base_currency=request.base_currency,
        ))
    expected_unpaid = sum(not value.settled for value in result.coupons)
    if len(flow_rows) != expected_unpaid:
        raise ValueError("swap report unpaid coupon count differs from the priced contract")
    return {"npv": render_ore_npv_report(
                npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED,
                delimiter=delimiter, na_string=na_string,
            ),
            "cashflow": render_ore_cashflow_report(
                flow_rows, number_format=OreCashflowNumberFormat.SOURCE_FIXED,
                delimiter=delimiter, na_string=na_string,
            )}
