"""Typed today's-market CCS report rows for the selected original contracts."""
from __future__ import annotations

import QuantLib as ql

from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.adapters.report_inputs.exposure_ccs_ledger import bind_ccs_report_ledger
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.reports.ore_npv import OreNpvReportRow

def ccs_npv_rows(assembly, book, diagnostic):
    base = assembly.report_request.base_currency
    asof = assembly.asof
    dc = ql.ActualActual(ql.ActualActual.ISDA)
    rows = []
    for contract in book.contracts:
        # ORE Swap::build takes NPV and notional currency from the first
        # source leg with a notional; its current coupon sets the notional.
        legs = sorted({coupon.leg_no for coupon in contract.coupons})
        candidates = [coupon for coupon in contract.coupons if coupon.leg_no == legs[0]]
        if not candidates or any(coupon.fixed_notional is None for coupon in candidates):
            raise ValueError("first notional-source leg must have explicit fixed notionals")
        first = min(candidates, key=lambda coupon: coupon.accrual_start)
        current = [coupon for coupon in candidates if coupon.accrual_start <= asof < coupon.accrual_end]
        if len(current) > 1:
            raise ValueError("overlapping current notional intervals")
        notional = current[0].fixed_notional if current else (
            first.fixed_notional if asof < first.accrual_start else 0.0)
        currency = first.currency
        fx_values = {flow.fx_local_to_base for flow in diagnostic.flows
                     if flow.trade_id == contract.trade_id and flow.currency == currency}
        if len(fx_values) != 1 or min(fx_values) <= 0:
            raise ValueError("first-leg NPV currency has no unique source FX conversion")
        fx = next(iter(fx_values))
        maturity = max(flow.payment_date for flow in (*contract.coupons, *contract.principal_events))
        npv_base = diagnostic.npv_base[contract.trade_id]
        rows.append(OreNpvReportRow(
            contract.trade_id, "Swap", maturity,
            dc.yearFraction(ql.Date.from_date(asof), ql.Date.from_date(maturity)),
            npv_base / fx, currency, npv_base, base, float(notional), currency,
            float(notional) * fx, contract.netting_set, contract.counterparty,
        ))
    return tuple(rows)


def price_exposure_ccs_ordinary(assembly,book) -> ExposureOrdinaryRows:
    """Use the independent ordinary source role, not the simulated t0 curve."""
    diagnostic = price_original_exposure_ccs(assembly.entrypoint, market=assembly, book=book)
    _, cashflows = bind_ccs_report_ledger(diagnostic,book,
        assembly.source_files["portfolioFile"].read_bytes(), assembly.asof,
        assembly.report_request.base_currency)
    return ExposureOrdinaryRows(ccs_npv_rows(assembly,book,diagnostic), cashflows)
