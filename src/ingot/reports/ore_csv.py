"""Write the small, native ORE CSV contract supported by the MVP.

This module deliberately formats only calculated in-memory results. It never
opens or copies an ORE output file; ORE remains an external test oracle.

Formatting is a boundary concern: typed values and explicit local/base
currency fields are rendered here, while numerical calculations remain in
pricing and market modules. Ordered header tuples are part of the comparison
contract.
"""
from __future__ import annotations

from pathlib import Path

from ingot.cashflows.swap_accrual import signed_swap_coupon_accrual
from ingot.domain import EvaluatedFXForward, PricingResult
from ingot.domain import CapFloorTrade, FXForward, FXSwap, Swap
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat, OreCashflowReportRow, fx_forward_cashflow_rows,
    render_ore_cashflow_report,
)
from ingot.reports.ore_npv import OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.publication import publish_report_files


def _render_npv(result: PricingResult, *, delimiter: str = ",",
                na_string: str = "#N/A", native_format: bool = False) -> str:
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
        if native_format:
            # Native ordinary report normalizes displayed zero PVs.
            npv = 0.0 if abs(npv) < 0.5e-6 else npv
            npv_base = 0.0 if abs(npv_base) < 0.5e-6 else npv_base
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
    if native_format:
        rows.sort(key=lambda row: row.trade_id)
    return render_ore_npv_report(
        rows, number_format=(OreNpvNumberFormat.SOURCE_FIXED if native_format
                             else OreNpvNumberFormat.CORE_SIGNIFICANT),
        delimiter=delimiter, na_string=na_string)


def _render_flows(
    result: PricingResult, *, evaluated_fx_forwards: tuple[EvaluatedFXForward, ...] = (),
    native_order: bool = False,
    report_only_cashflows: tuple[OreCashflowReportRow, ...] = (),
    delimiter: str = ",",
    na_string: str = "#N/A",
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
        leg = trade.legs[flow.leg_no]
        is_projected = (leg.leg_type == "float" and
                        flow.fixing_date is not None and flow.fixing_date > result.context.asof)
        rows.append(OreCashflowReportRow(
            trade_id=flow.trade_id, trade_type="Swap", cashflow_no=flow.cashflow_no,
            leg_no=flow.leg_no, payment_date=flow.pay_date,
            flow_type="InterestProjected" if is_projected else "Interest",
            amount=priced.amount, currency=flow.currency, coupon=flow.coupon,
            accrual=flow.accrual, accrual_start=flow.accrual_start,
            accrual_end=flow.accrual_end,
            accrued_amount=signed_swap_coupon_accrual(flow, leg, result.context.asof),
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
    if report_only_cashflows:
        if (not isinstance(report_only_cashflows, tuple)
                or any(not isinstance(row, OreCashflowReportRow) for row in report_only_cashflows)):
            raise TypeError("report-only cashflows must be typed ORE rows")
        existing = {(row.trade_id, row.leg_no, row.cashflow_no) for row in rows}
        historical = {(row.trade_id, row.leg_no, row.cashflow_no)
                      for row in report_only_cashflows}
        if len(historical) != len(report_only_cashflows) or existing.intersection(historical):
            raise ValueError("report-only cashflow identities collide with valued rows")
        rows.extend(report_only_cashflows)
        # Native cashflow reports are ordered by trade, leg, then coupon
        # number. Report-only history and as-of rows must join the live rows
        # at their contractual positions rather than being appended after all
        # priced future coupons.
        rows.sort(key=lambda row: (order.get(row.trade_id, 0), row.leg_no, row.cashflow_no))
    return render_ore_cashflow_report(rows, number_format=OreCashflowNumberFormat.CORE,
                                      delimiter=delimiter, na_string=na_string)


def render_pricing_result_npv_csv(result: PricingResult, *, native_format: bool = False) -> str:
    """Render the standard ORE NPV CSV from an ordinary priced result."""
    if not isinstance(result, PricingResult):
        raise TypeError("ordinary PricingResult is required")
    return _render_npv(result, native_format=native_format)


def render_pricing_result_cashflow_csv(
    result: PricingResult, *, evaluated_fx_forwards: tuple[EvaluatedFXForward, ...] = (),
    native_order: bool = False,
) -> str:
    """Render ordinary cashflows from source-priced trades and their typed FX legs."""
    if not isinstance(result, PricingResult):
        raise TypeError("ordinary PricingResult is required")
    return _render_flows(result, evaluated_fx_forwards=evaluated_fx_forwards,
                         native_order=native_order)


def render_report_contents(
    result: PricingResult, reports: dict[str, str], *,
    report_only_cashflows: tuple[OreCashflowReportRow, ...] = (),
    csv_separator: str = ",",
    report_na_string: str = "#N/A",
) -> dict[str, str]:
    """Render requested ordinary CSV contents without writing any files."""
    unsupported = set(reports) - {"npv", "cashflow", "flows"}
    if unsupported:
        raise ValueError(f"unsupported report(s): {', '.join(sorted(unsupported))}")
    from ingot.adapters.ore_swap_pricing import ConfiguredEurSwapPricingResult
    if isinstance(result, ConfiguredEurSwapPricingResult):
        if report_only_cashflows:
            raise ValueError("report-only paid cashflows are not bound to this pricing route")
        from .ore_swap import render_ore_swap_reports
        source_swap = render_ore_swap_reports(
            result, delimiter=csv_separator, na_string=report_na_string)
    else:
        source_swap = None
    rendered: dict[str, str] = {}
    for analytic, filename in reports.items():
        name = Path(filename)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"report filename must stay within output directory: {filename!r}")
        if filename.casefold() in {existing.casefold() for existing in rendered}:
            raise ValueError(f"multiple reports target the same file: {filename}")
        rendered[filename] = source_swap[analytic] if source_swap is not None else (
            _render_npv(result, delimiter=csv_separator, na_string=report_na_string)
            if analytic == "npv" else _render_flows(
                result, evaluated_fx_forwards=result.evaluated_fx_forwards,
                report_only_cashflows=report_only_cashflows if analytic == "cashflow" else (),
                delimiter=csv_separator, na_string=report_na_string))
    return rendered


def write_reports(result: PricingResult, output_dir: Path, reports: dict[str, str], *,
                  report_only_cashflows: tuple[OreCashflowReportRow, ...] = (),
                  csv_separator: str = ",", report_na_string: str = "#N/A") -> None:
    """Render all requested CSVs before publishing them with rollback."""
    rendered = {Path(output_dir) / name: content
                for name, content in render_report_contents(
                    result, reports, report_only_cashflows=report_only_cashflows,
                    csv_separator=csv_separator, report_na_string=report_na_string).items()}

    publish_report_files(rendered)
