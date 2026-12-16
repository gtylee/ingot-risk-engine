"""Write the small, native ORE CSV contract supported by the MVP.

This module deliberately formats only calculated in-memory results. It never
opens or copies an ORE output file; ORE remains an external test oracle.

Formatting is a boundary concern: typed values and explicit local/base
currency fields are rendered here, while numerical calculations remain in
pricing and market modules. Ordered header tuples are part of the comparison
contract.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

from ingot.domain import EvaluatedFXForward, PricingResult
from ingot.domain import CapFloorTrade, FXForward, FXSwap, Swap
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat, OreCashflowReportRow, fx_forward_cashflow_rows,
    render_ore_cashflow_report,
)
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.reports.ore_csv_schema import _maturity_time


def _render_npv(result: PricingResult) -> str:
    """Render one NPV row per trade using typed local/base valuations."""
    valuations = {valuation.trade_id: valuation for valuation in result.valuations}
    rows: list[OreNpvReportRow] = []
    for trade in result.trades:
        valuation = valuations.get(trade.trade_id)
        if valuation is None:
            raise ValueError(f"missing typed valuation for trade {trade.trade_id!r}")
        maturity = valuation.maturity
        currency = valuation.npv_currency
        npv = valuation.npv_local
        npv_base = valuation.npv_base
        notional = valuation.notional
        notional_currency = valuation.notional_currency
        notional_base = valuation.notional_base
        rows.append(OreNpvReportRow(
            trade_id=trade.trade_id,
            trade_type="Swap" if isinstance(trade, Swap) else "CapFloor" if isinstance(trade, CapFloorTrade) else "FxSwap" if isinstance(trade, FXSwap) else "FxForward",
            maturity=maturity,
            maturity_time=_maturity_time(result.context.asof, maturity),
            npv_local=npv, npv_currency=currency, npv_base=npv_base,
            base_currency=result.context.base_currency, notional=notional,
            notional_currency=notional_currency, notional_base=notional_base,
            netting_set=trade.netting_set, counterparty=trade.counterparty,
        ))
    return render_ore_npv_report(rows, number_format=OreNpvNumberFormat.CORE_SIGNIFICANT)


def _render_flows(
    result: PricingResult, *, evaluated_fx_forwards: tuple[EvaluatedFXForward, ...] = (),
    native_order: bool = False,
) -> str:
    """Render evaluated signed swap flows and cap/floor optionlet rows."""
    rows: list[OreCashflowReportRow] = []
    trades_by_id = {trade.trade_id: trade for trade in result.trades}
    fx_by_id = {row.trade_id: row for row in evaluated_fx_forwards}
    if (len(fx_by_id) != len(evaluated_fx_forwards)
            or set(fx_by_id) != {trade_id for trade_id, trade in trades_by_id.items()
                                 if isinstance(trade, FXForward)}):
        raise ValueError("cashflow FX evaluations must cover exactly the selected forwards")
    for priced in result.cashflows:
        flow = priced.flow
        trade = trades_by_id[flow.trade_id]
        is_projected = (trade.legs[flow.leg_no].leg_type == "float" and
                        flow.fixing_date is not None and flow.fixing_date > result.context.asof)
        rows.append(OreCashflowReportRow(
            trade_id=flow.trade_id, trade_type="Swap", cashflow_no=flow.cashflow_no,
            leg_no=flow.leg_no, payment_date=flow.pay_date,
            flow_type="InterestProjected" if is_projected else "Interest",
            amount=priced.amount, currency=flow.currency, coupon=flow.coupon,
            accrual=flow.accrual, accrual_start=flow.accrual_start,
            accrual_end=flow.accrual_end, accrued_amount=0.0,
            fixing_date=flow.fixing_date, fixing_value=flow.fixing_value,
            notional=flow.notional, discount_factor=flow.discount_factor,
            present_value=priced.present_value,
            fx_rate_local_to_base=flow.fx_to_base,
            present_value_base=(priced.present_value if priced.present_value_base is None
                                and flow.currency == result.context.base_currency
                                else priced.present_value_base),
            base_currency=result.context.base_currency,
        ))
    for valuation in result.capfloor_valuations:
        trade = trades_by_id[valuation.trade_id]
        for optionlet in valuation.optionlets:
            fixing_date = optionlet.fixing_date
            projected = fixing_date > result.context.asof
            is_cap = trade.option_type == "cap"
            rows.append(OreCashflowReportRow(
                trade_id=trade.trade_id, trade_type="CapFloor",
                cashflow_no=optionlet.optionlet_no, leg_no=0,
                payment_date=optionlet.pay_date,
                flow_type="InterestProjected" if projected else "Interest",
                amount=optionlet.amount, currency=trade.currency,
                coupon=optionlet.option_rate, accrual=optionlet.coupon_accrual,
                accrual_start=optionlet.coupon_start, accrual_end=optionlet.coupon_end,
                accrued_amount=optionlet.accrued_amount, fixing_date=fixing_date,
                fixing_value=optionlet.fixing_value, notional=optionlet.position * optionlet.notional,
                discount_factor=optionlet.discount_factor,
                present_value=optionlet.present_value,
                fx_rate_local_to_base=valuation.fx_to_base,
                present_value_base=optionlet.present_value * valuation.fx_to_base,
                base_currency=result.context.base_currency,
                floor_strike=optionlet.strike if not is_cap else None,
                cap_strike=optionlet.strike if is_cap else None,
                floor_volatility=optionlet.volatility if projected and not is_cap else None,
                cap_volatility=optionlet.volatility if projected and is_cap else None,
                effective_floor_volatility=optionlet.effective_volatility if projected and not is_cap else None,
                effective_cap_volatility=optionlet.effective_volatility if projected and is_cap else None,
            ))
    for flow in result.fx_swap_cashflows:
        rows.append(OreCashflowReportRow(
            trade_id=flow.trade_id, trade_type="FxSwap", cashflow_no=1,
            leg_no=flow.leg_no, payment_date=flow.payment_date, flow_type="Notional",
            amount=flow.amount, currency=flow.currency,
            coupon=None, accrual=None, accrual_start=None, accrual_end=None,
            accrued_amount=None, fixing_date=None, fixing_value=None, notional=None,
            discount_factor=flow.discount_factor, present_value=flow.present_value,
            fx_rate_local_to_base=flow.fx_rate_local_to_base,
            present_value_base=flow.present_value_base,
            base_currency=result.context.base_currency,
        ))
    for trade_id, evaluated in fx_by_id.items():
        trade = trades_by_id[trade_id]
        assert isinstance(trade, FXForward)
        rows.extend(fx_forward_cashflow_rows(trade, evaluated, result.context.base_currency))
    order = {trade.trade_id: i for i, trade in enumerate(result.trades)}
    if native_order:
        rows.sort(key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no))
    else:
        rows.sort(key=lambda row: (order.get(row.trade_id, 0), row.cashflow_no))
    return render_ore_cashflow_report(rows, number_format=OreCashflowNumberFormat.CORE)


def render_pricing_result_npv_csv(result: PricingResult) -> str:
    """Render the standard ORE NPV CSV from an ordinary priced result."""
    if not isinstance(result, PricingResult):
        raise TypeError("ordinary PricingResult is required")
    return _render_npv(result)


def render_pricing_result_cashflow_csv(
    result: PricingResult, *, evaluated_fx_forwards: tuple[EvaluatedFXForward, ...] = (),
    native_order: bool = False,
) -> str:
    """Render ordinary cashflows from source-priced trades and their typed FX legs."""
    if not isinstance(result, PricingResult):
        raise TypeError("ordinary PricingResult is required")
    return _render_flows(result, evaluated_fx_forwards=evaluated_fx_forwards,
                         native_order=native_order)


def write_reports(result: PricingResult, output_dir: Path, reports: dict[str, str]) -> None:
    """Render then atomically publish requested reports after validating names.

    Every report is rendered before any final destination is replaced. Temporary
    files are created beside their targets so replacement is atomic on the
    destination filesystem; failures clean up staged files.
    """
    unsupported = set(reports) - {"npv", "cashflow", "flows"}
    if unsupported:
        raise ValueError(f"unsupported report(s): {', '.join(sorted(unsupported))}")
    from ingot.adapters.ore_swap_pricing import ConfiguredEurSwapPricingResult
    if isinstance(result, ConfiguredEurSwapPricingResult):
        from .ore_swap import render_ore_swap_reports
        source_swap = render_ore_swap_reports(result)
    else:
        source_swap = None
    rendered: dict[Path, str] = {}
    for analytic, filename in reports.items():
        name = Path(filename)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"report filename must stay within output directory: {filename!r}")
        path = Path(output_dir) / name
        if path in rendered:
            raise ValueError(f"multiple reports target the same file: {path}")
        rendered[path] = source_swap[analytic] if source_swap is not None else (
            _render_npv(result) if analytic == "npv" else _render_flows(result))

    # Prepare all contents first; stage files beside destinations before exposing
    # any final filename. This avoids partial output on request/render failures.
    staged: list[tuple[Path, Path]] = []
    try:
        for target, content in rendered.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            temp_path = Path(temporary)
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
            staged.append((temp_path, target))
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
