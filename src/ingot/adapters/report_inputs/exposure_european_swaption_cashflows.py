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
import QuantLib as ql
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _py_date, _ql_date
from ingot.adapters.report_inputs.exposure_european_swaption_types import EuropeanSwaptionContract

def _cashflow_rows(
    contract: EuropeanSwaptionContract,
    asof: ql.Date,
    discount: ql.YieldTermStructureHandle,
    fixed_leg: ql.Leg,
    floating_leg: ql.Leg,
) -> tuple[OreCashflowReportRow, ...]:
    rows: list[OreCashflowReportRow] = []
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
            rows.append(OreCashflowReportRow(
                trade_id=contract.trade_id, trade_type="Swaption", cashflow_no=flow_no,
                leg_no=leg_no, payment_date=_py_date(flow.date()), flow_type=flow_type,
                amount=amount, currency=amount_currency, coupon=float(coupon.rate()),
                accrual=float(coupon.accrualPeriod()),
                accrual_start=_py_date(coupon.accrualStartDate()),
                accrual_end=_py_date(coupon.accrualEndDate()), accrued_amount=0.0,
                fixing_date=_py_date(fixing_date) if fixing_date is not None else None,
                fixing_value=fixing_value,
                notional=float(coupon.nominal()) * multiplier, discount_factor=df,
                present_value=amount * df, fx_rate_local_to_base=1.0,
                present_value_base=amount * df, base_currency="EUR",
            ))
    if contract.premium_pay_date is not None and contract.premium_amount:
        pay_date = _ql_date(contract.premium_pay_date)
        amount = -contract.position_sign * contract.premium_amount
        df = 0.0 if pay_date < asof else float(discount.discount(pay_date))
        pv = amount * df
        rows.append(OreCashflowReportRow(
            trade_id=contract.trade_id, trade_type="Swaption", cashflow_no=1,
            leg_no=2, payment_date=contract.premium_pay_date, flow_type="Premium",
            amount=amount, currency=contract.premium_currency, coupon=None, accrual=None,
            accrual_start=None, accrual_end=None, accrued_amount=None,
            fixing_date=None, fixing_value=None, notional=None, discount_factor=df,
            present_value=pv, fx_rate_local_to_base=1.0, present_value_base=pv,
            base_currency="EUR",
        ))
    return tuple(rows)
