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
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _py_date, _ql_date
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract

def _cashflow_rows(
    contract: EuropeanSwaptionContract,
    asof: ql.Date,
    discount: ql.YieldTermStructureHandle,
    fixed_leg: ql.Leg,
    floating_leg: ql.Leg,
) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    multiplier = contract.position_sign
    for leg_no, leg, payer, floating in (
        (0, floating_leg, contract.floating_payer, True),
        (1, fixed_leg, contract.fixed_payer, False),
    ):
        for flow_no, flow in enumerate(leg, start=1):
            if flow.hasOccurred(asof):
                continue
            if floating:
                coupon = ql.as_floating_rate_coupon(flow)
                fixing_date = coupon.fixingDate()
                fixing_value = float(coupon.rate())
                flow_type = "InterestProjected" if fixing_date > asof else "Interest"
            else:
                coupon = ql.as_coupon(flow)
                fixing_date = None
                fixing_value = None
                flow_type = "Interest"
            payer_sign = -1.0 if payer else 1.0
            amount = payer_sign * multiplier * float(flow.amount())
            df = 0.0 if flow.date() < asof else float(discount.discount(flow.date()))
            amount_currency = contract.currency
            row = {
                "#TradeId": contract.trade_id,
                "Type": "Swaption",
                "CashflowNo": flow_no,
                "LegNo": leg_no,
                "PayDate": _py_date(flow.date()).isoformat(),
                "FlowType": flow_type,
                "Amount": amount,
                "Currency": amount_currency,
                "Coupon": float(coupon.rate()),
                "Accrual": float(coupon.accrualPeriod()),
                "AccrualStartDate": _py_date(coupon.accrualStartDate()).isoformat(),
                "AccrualEndDate": _py_date(coupon.accrualEndDate()).isoformat(),
                "AccruedAmount": 0.0,
                "fixingDate": _py_date(fixing_date).isoformat() if fixing_date is not None else NA,
                "fixingValue": fixing_value if fixing_value is not None else NA,
                "Notional": float(coupon.nominal()) * multiplier,
                "DiscountFactor": df,
                "PresentValue": amount * df,
                "FXRate(Local-Base)": 1.0,
                "PresentValue(Base)": amount * df,
                "BaseCurrency": "EUR",
                "FloorStrike": NA,
                "CapStrike": NA,
                "FloorVolatility": NA,
                "CapVolatility": NA,
                "EffectiveFloorVolatility": NA,
                "EffectiveCapVolatility": NA,
            }
            rows.append(row)
    if contract.premium_pay_date is not None and contract.premium_amount:
        pay_date = _ql_date(contract.premium_pay_date)
        amount = -contract.position_sign * contract.premium_amount
        df = 0.0 if pay_date < asof else float(discount.discount(pay_date))
        pv = amount * df
        rows.append({
            "#TradeId": contract.trade_id,
            "Type": "Swaption",
            "CashflowNo": 1,
            "LegNo": 2,
            "PayDate": contract.premium_pay_date.isoformat(),
            "FlowType": "Premium",
            "Amount": amount,
            "Currency": contract.premium_currency,
            "Coupon": NA,
            "Accrual": NA,
            "AccrualStartDate": NA,
            "AccrualEndDate": NA,
            "AccruedAmount": NA,
            "fixingDate": NA,
            "fixingValue": NA,
            "Notional": NA,
            "DiscountFactor": df,
            "PresentValue": pv,
            "FXRate(Local-Base)": 1.0,
            "PresentValue(Base)": pv,
            "BaseCurrency": "EUR",
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    return tuple(rows)
