"""Computed ORE-format reports for the original Exposure CCS portfolio.

The adapter first prices the unchanged source portfolio through the bounded
Exposure market path. It then maps those valued coupons and principal events
to ORE's deterministic additional-results and cashflow report schemas.
"""
from __future__ import annotations
from datetime import date
from math import isclose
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
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.adapters.report_inputs.exposure_ccs_results import _accrued_amount, _coupon_notional, _principal_fixing, _source_day_counters
from ingot.adapters.report_inputs.exposure_ccs_types import ExposureCCSReportError

def _cashflow_rows(
    contract: CCSContract,
    contract_flows: tuple[CCSValuedFlow, ...],
    day_counters: Mapping[tuple[str, int], ql.DayCounter],
    asof: date,
    base_currency: str,
) -> tuple[OreCashflowReportRow, ...]:
    # The source diagnostic's FX and PV fields are explicitly EUR-valued; pass
    # that source role into the report type instead of relying on a type default.
    by_id = {flow.flow_id: flow for flow in contract_flows}
    rows: list[OreCashflowReportRow] = []
    principal_numbers: dict[int, int] = {0: 0, 1: 0}

    for coupon in contract.coupons:
        flow = by_id.get(f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon")
        if flow is None:
            if coupon.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid coupon flow {contract.trade_id}:{coupon.leg_no}:{coupon.number}")
            continue
        if flow.rate is None:
            raise ExposureCCSReportError(f"computed coupon has no rate: {flow.flow_id}")
        if (coupon.index is None) != (flow.report_fixing_value is None):
            raise ExposureCCSReportError("computed native fixing field differs from coupon type")
        notional = _coupon_notional(coupon, flow)
        projected = coupon.index is not None and coupon.fixing_date is not None and coupon.fixing_date > asof
        local_pv = flow.signed_amount_local * flow.discount_factor
        accrued = _accrued_amount(coupon, day_counters[(contract.trade_id, coupon.leg_no)],
                                  notional, flow.rate, asof)
        if (flow.discount_factor <= 0 or flow.fx_local_to_base <= 0
                or not isclose(local_pv * flow.fx_local_to_base, flow.present_value_base,
                               rel_tol=1e-12, abs_tol=2e-8)):
            raise ExposureCCSReportError("CCS report cashflow value does not reconcile to local and base ledger")
        rows.append(OreCashflowReportRow(
            trade_id=contract.trade_id, trade_type="Swap", cashflow_no=coupon.number,
            leg_no=coupon.leg_no, payment_date=flow.payment_date,
            flow_type="InterestProjected" if projected else "Interest",
            amount=flow.signed_amount_local, currency=flow.currency, coupon=flow.rate,
            accrual=coupon.accrual, accrual_start=coupon.accrual_start,
            accrual_end=coupon.accrual_end, accrued_amount=accrued,
            fixing_date=coupon.fixing_date,
            fixing_value=flow.report_fixing_value,
            notional=notional, discount_factor=flow.discount_factor,
            present_value=local_pv, fx_rate_local_to_base=flow.fx_local_to_base,
            present_value_base=flow.present_value_base, base_currency=base_currency,
        ))

    for event in contract.principal_events:
        principal_numbers[event.leg_no] += 1
        flow = by_id.get(event.event_id)
        if flow is None:
            if event.payment_date > asof:
                raise ExposureCCSReportError(f"missing unpaid principal flow {event.event_id}")
            continue
        fixing_date, fixing_value = _principal_fixing(event, flow)
        local_pv = flow.signed_amount_local * flow.discount_factor
        if (flow.discount_factor <= 0 or flow.fx_local_to_base <= 0
                or not isclose(local_pv * flow.fx_local_to_base, flow.present_value_base,
                               rel_tol=1e-12, abs_tol=2e-8)):
            raise ExposureCCSReportError("CCS principal value does not reconcile to local and base ledger")
        rows.append(OreCashflowReportRow(
            trade_id=contract.trade_id, trade_type="Swap",
            cashflow_no=principal_numbers[event.leg_no], leg_no=event.leg_no + 2,
            payment_date=flow.payment_date, flow_type="Notional",
            amount=flow.signed_amount_local, currency=flow.currency, coupon=None,
            accrual=None, accrual_start=None, accrual_end=None,
            accrued_amount=None, fixing_date=fixing_date, fixing_value=fixing_value,
            notional=None, discount_factor=flow.discount_factor,
            present_value=local_pv, fx_rate_local_to_base=flow.fx_local_to_base,
            present_value_base=flow.present_value_base, base_currency=base_currency,
        ))

    # The native report loops the portfolio's ordered trade map, then leg and cashflow.
    rows.sort(key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no))
    observed = {(row.trade_id, row.leg_no, row.cashflow_no) for row in rows}
    if len(observed) != len(rows):
        raise ExposureCCSReportError(f"duplicate native cashflow identity for {contract.trade_id}")
    return tuple(rows)


def bind_ccs_report_ledger(diagnostic, book, portfolio_xml, asof, base_currency):
    """Bind computed source ledger once to typed native report rows."""
    from hashlib import sha256
    hashes = diagnostic.source_sha256
    if (hashes.get("oreXml") is None or hashes.get("portfolioFile") != book.source_sha256
            or sha256(portfolio_xml).hexdigest() != book.source_sha256
            or hashes.get("conventionsFile") != book.fx_convention_sha256):
        raise ExposureCCSReportError("computed CCS values and raw report sources differ")
    if not base_currency or base_currency != diagnostic.base_currency:
        raise ExposureCCSReportError("CCS report requires selected NPV base currency")
    counters = _source_day_counters(portfolio_xml, book)
    by_trade = {contract.trade_id: [] for contract in book.contracts}
    for flow in diagnostic.flows:
        if flow.trade_id not in by_trade:
            raise ExposureCCSReportError(f"computed flow has unknown trade ID {flow.trade_id}")
        by_trade[flow.trade_id].append(flow)
    cashflows = tuple(row for contract in book.contracts for row in _cashflow_rows(
        contract, tuple(by_trade[contract.trade_id]), counters, asof, base_currency))
    if len(cashflows) != len(diagnostic.flows):
        raise ExposureCCSReportError("not every computed unpaid coupon or principal has a report row")
    return by_trade, cashflows
