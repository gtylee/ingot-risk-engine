"""Computed ORE-format reports for the original Exposure CCS portfolio.

The adapter first prices the unchanged source portfolio through the bounded
Exposure market path. It then maps those valued coupons and principal events
to ORE's deterministic additional-results and cashflow report schemas.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import (
    CCSValuedFlow,
    ExposureCCSDiagnostic,
    price_original_exposure_ccs,
)
from ingot.products.ccs import (
    CCSContract,
    CCSContractBook,
    CCSCoupon,
    CCSPrincipalEvent,
)
from ingot.adapters.product_inputs.ore_ccs import UnsupportedCCSContract, compile_exposure_ccs
from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NA, _csv
from ingot.adapters.report_inputs.exposure_ccs_results import _accrued_amount, _coupon_notional, _principal_fixing
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSCashflowRow, ExposureCCSReportError

def _cashflow_rows(
    contract: CCSContract,
    contract_flows: tuple[CCSValuedFlow, ...],
    day_counters: Mapping[tuple[str, int], ql.DayCounter],
    asof: date,
) -> tuple[ExposureCCSCashflowRow, ...]:
    # The source diagnostic's FX and PV fields are explicitly EUR-valued; pass
    # that source role into the report type instead of relying on a type default.
    by_id = {flow.flow_id: flow for flow in contract_flows}
    rows: list[ExposureCCSCashflowRow] = []
    principal_numbers: dict[int, int] = {0: 0, 1: 0}

    for coupon in contract.coupons:
        flow = by_id.get(f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon")
        if flow is None:
            if coupon.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid coupon flow {contract.trade_id}:{coupon.leg_no}:{coupon.number}")
            continue
        if flow.rate is None:
            raise ExposureCCSReportError(f"computed coupon has no rate: {flow.flow_id}")
        notional = _coupon_notional(coupon, flow)
        projected = coupon.index is not None and coupon.fixing_date is not None and coupon.fixing_date > asof
        rows.append(ExposureCCSCashflowRow(
            contract.trade_id, coupon.number, coupon.leg_no, flow.payment_date,
            "InterestProjected" if projected else "Interest", flow.signed_amount_local,
            flow.currency, flow.rate, coupon.accrual, coupon.accrual_start, coupon.accrual_end,
            _accrued_amount(coupon, day_counters[(contract.trade_id, coupon.leg_no)],
                            notional, flow.rate, asof),
            coupon.fixing_date,
            flow.rate - coupon.spread if coupon.index is not None else None,
            notional, flow.discount_factor, flow.signed_amount_local * flow.discount_factor,
            flow.fx_local_to_eur, flow.present_value_eur, base_currency="EUR",
        ))

    for event in contract.principal_events:
        principal_numbers[event.leg_no] += 1
        flow = by_id.get(event.event_id)
        if flow is None:
            if event.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid principal flow {event.event_id}")
            continue
        fixing_date, fixing_value = _principal_fixing(event, flow)
        rows.append(ExposureCCSCashflowRow(
            contract.trade_id, principal_numbers[event.leg_no], event.leg_no + 2,
            flow.payment_date, "Notional", flow.signed_amount_local, flow.currency,
            None, None, None, None, None, fixing_date, fixing_value, None,
            flow.discount_factor, flow.signed_amount_local * flow.discount_factor,
            flow.fx_local_to_eur, flow.present_value_eur, base_currency="EUR",
        ))

    # The native report loops the portfolio's ordered trade map, then leg and cashflow.
    rows.sort(key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no))
    observed = {(row.trade_id, row.leg_no, row.cashflow_no) for row in rows}
    if len(observed) != len(rows):
        raise ExposureCCSReportError(f"duplicate native cashflow identity for {contract.trade_id}")
    return tuple(rows)
