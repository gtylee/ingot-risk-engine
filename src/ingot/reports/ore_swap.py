"""Computed ORE-format rows for configured source-bound EUR swap pricing."""
from __future__ import annotations

from math import isfinite
from ingot.adapters.ore_swap_pricing import ConfiguredEurSwapPricingResult
from .ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _csv, _maturity_time


def _num(value: float, places: int) -> str:
    if not isfinite(value):
        raise ValueError("report number must be computed and finite")
    return format(value, f".{places}f")


def render_ore_swap_reports(result: ConfiguredEurSwapPricingResult) -> dict[str, str]:
    if not isinstance(result, ConfiguredEurSwapPricingResult):
        raise TypeError("typed configured EUR swap pricing result required")
    request = result.request
    legs = {(leg.trade_id, leg.leg_number): leg for leg in request.legs}
    npvs = dict(result.npvs)
    npv_rows = []
    for trade_id, cp, netting in request.counterparties:
        maturity = max(leg.terms.end for leg in request.legs if leg.trade_id == trade_id)
        notional = max(leg.terms.notional for leg in request.legs if leg.trade_id == trade_id)
        value = npvs[trade_id]
        npv_rows.append({
            "#TradeId": trade_id, "TradeType": "Swap", "Maturity": maturity.isoformat(),
            "MaturityTime": _num(_maturity_time(request.asof, maturity), 6),
            "NPV": _num(value, 6), "NpvCurrency": "EUR", "NPV(Base)": _num(value, 6),
            "BaseCurrency": request.base_currency, "Notional": _num(notional, 2),
            "NotionalCurrency": "EUR", "Notional(Base)": _num(notional, 2),
            "NettingSet": netting, "CounterParty": cp,
        })
    flow_rows = []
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
        flow_rows.append({
            "#TradeId": value.trade_id, "Type": "Swap", "CashflowNo": value.coupon_number,
            "LegNo": value.leg_number - 1, "PayDate": value.payment_date.isoformat(),
            "FlowType": value.flow_type,
            "Amount": _num(value.signed_amount, 4), "Currency": "EUR",
            "Coupon": _num(rate, 10), "Accrual": _num(accrual, 10),
            "AccrualStartDate": value.accrual_start.isoformat(),
            "AccrualEndDate": value.accrual_end.isoformat(),
            "AccruedAmount": _num(value.signed_accrued_amount, 4),
            "fixingDate": fixing_date.isoformat() if fixing_date else NA,
            "fixingValue": _num(fixing_value, 10) if fixing_value is not None else NA,
            "Notional": _num(value.notional, 4),
            "DiscountFactor": _num(factor, 10),
            "PresentValue": _num(value.signed_npv, 10),
            "FXRate(Local-Base)": _num(1.0, 10),
            "PresentValue(Base)": _num(value.signed_npv, 10),
            "BaseCurrency": request.base_currency,
            "FloorStrike": NA, "CapStrike": NA, "FloorVolatility": NA,
            "CapVolatility": NA, "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    expected_unpaid = sum(not value.settled for value in result.coupons)
    if len(flow_rows) != expected_unpaid:
        raise ValueError("swap report unpaid coupon count differs from the priced contract")
    return {"npv": _csv(NPV_COLUMNS, npv_rows),
            "cashflow": _csv(FLOW_COLUMNS, flow_rows)}
