"""Write the small, native ORE CSV contract supported by the MVP.

This module deliberately formats only calculated in-memory results. It never
opens or copies an ORE output file; ORE remains an external test oracle.

Formatting is a boundary concern: typed values and explicit local/base
currency fields are rendered here, while numerical calculations remain in
pricing and market modules. Ordered header tuples are part of the comparison
contract.
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import tempfile
from datetime import date
from calendar import isleap

from ingot.domain import PricingResult
from ingot.domain import CapFloorTrade, FXForward, Swap

NPV_COLUMNS = (
    "#TradeId", "TradeType", "Maturity", "MaturityTime", "NPV",
    "NpvCurrency", "NPV(Base)", "BaseCurrency", "Notional",
    "NotionalCurrency", "Notional(Base)", "NettingSet", "CounterParty",
)
FLOW_COLUMNS = (
    "#TradeId", "Type", "CashflowNo", "LegNo", "PayDate", "FlowType",
    "Amount", "Currency", "Coupon", "Accrual", "AccrualStartDate",
    "AccrualEndDate", "AccruedAmount", "fixingDate", "fixingValue",
    "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency", "FloorStrike", "CapStrike",
    "FloorVolatility", "CapVolatility",
    "EffectiveFloorVolatility", "EffectiveCapVolatility",
)
NA = "#N/A"


def _num(value: float) -> str:
    return format(float(value), ".15g")


def _maturity_time(start: date, end: date) -> float:
    """Actual/Actual (ISDA) maturity coordinate used in the ORE NPV report."""
    if end < start:
        return -_maturity_time(end, start)
    fraction = 0.0
    while start.year < end.year:
        boundary = date(start.year + 1, 1, 1)
        fraction += (boundary - start).days / (366 if isleap(start.year) else 365)
        start = boundary
    return fraction + (end - start).days / (366 if isleap(start.year) else 365)


def _csv(columns: tuple[str, ...], rows: list[dict[str, object]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _render_npv(result: PricingResult) -> str:
    """Render one NPV row per trade using typed local/base valuations."""
    flows_by_trade: dict[str, list] = {}
    for priced in result.cashflows:
        flows_by_trade.setdefault(priced.flow.trade_id, []).append(priced.flow)
    valuations = {valuation.trade_id: valuation for valuation in result.valuations}
    rows = []
    for trade in result.trades:
        valuation = valuations.get(trade.trade_id)
        flows = flows_by_trade.get(trade.trade_id, [])
        if valuation is not None:
            maturity = valuation.maturity
            currency = valuation.npv_currency
            npv = valuation.npv_local
            npv_base = valuation.npv_base
            notional = valuation.notional
            notional_currency = valuation.notional_currency
            notional_base = valuation.notional_base
        else:
            # Backward-compatible path for the first slice's hand-built unit
            # fixtures. Production engine results provide explicit valuations.
            if not isinstance(trade, Swap):
                raise ValueError(f"missing typed valuation for trade {trade.trade_id!r}")
            maturity = max((flow.pay_date for flow in flows), default=max(leg.end for leg in trade.legs))
            currencies = {leg.currency for leg in trade.legs}
            notionals = [abs(leg.notional) for leg in trade.legs]
            currency = next(iter(currencies)) if len(currencies) == 1 else NA
            npv = result.npvs[trade.trade_id]
            same_base = currency == result.context.base_currency
            npv_base = npv if same_base else None
            notional = max(notionals, default=0.0)
            notional_currency = currency
            notional_base = notional if same_base else None
        rows.append({
            "#TradeId": trade.trade_id,
            "TradeType": "Swap" if isinstance(trade, Swap) else "CapFloor" if isinstance(trade, CapFloorTrade) else "FxForward",
            "Maturity": maturity.isoformat(),
            "MaturityTime": format(_maturity_time(result.context.asof, maturity), ".6f"),
            "NPV": _num(npv), "NpvCurrency": currency,
            "NPV(Base)": _num(npv_base) if npv_base is not None else NA,
            "BaseCurrency": result.context.base_currency,
            "Notional": _num(notional),
            "NotionalCurrency": notional_currency,
            "Notional(Base)": _num(notional_base) if notional_base is not None else NA,
            "NettingSet": trade.netting_set, "CounterParty": trade.counterparty,
        })
    return _csv(NPV_COLUMNS, rows)


def _render_flows(result: PricingResult) -> str:
    """Render evaluated signed swap flows and cap/floor optionlet rows."""
    if any(isinstance(trade, FXForward) for trade in result.trades):
        raise ValueError("cashflow report for FX forwards is not supported; request NPV only")
    rows = []
    trades_by_id = {trade.trade_id: trade for trade in result.trades}
    for priced in result.cashflows:
        flow = priced.flow
        trade = trades_by_id[flow.trade_id]
        is_projected = (trade.legs[flow.leg_no].leg_type == "float" and
                        flow.fixing_date is not None and flow.fixing_date > result.context.asof)
        rows.append({
            "#TradeId": flow.trade_id,
            "Type": "Swap",
            "CashflowNo": flow.cashflow_no,
            "LegNo": flow.leg_no,
            "PayDate": flow.pay_date.isoformat(),
            "FlowType": "InterestProjected" if is_projected else "Interest",
            "Amount": format(priced.amount, ".4f"), "Currency": flow.currency,
            "Coupon": _num(flow.coupon), "Accrual": _num(flow.accrual),
            "AccrualStartDate": flow.accrual_start.isoformat(),
            "AccrualEndDate": flow.accrual_end.isoformat(),
            "AccruedAmount": "0",
            "fixingDate": flow.fixing_date.isoformat() if flow.fixing_date else NA,
            "fixingValue": _num(flow.fixing_value) if flow.fixing_value is not None else NA,
            "Notional": _num(flow.notional),
            "DiscountFactor": _num(flow.discount_factor),
            "PresentValue": _num(priced.present_value),
            "FXRate(Local-Base)": "1" if flow.currency == result.context.base_currency else NA,
            "PresentValue(Base)": _num(priced.present_value) if flow.currency == result.context.base_currency else NA,
            "BaseCurrency": result.context.base_currency,
            "FloorStrike": NA, "CapStrike": NA, "FloorVolatility": NA, "CapVolatility": NA,
            "EffectiveFloorVolatility": NA, "EffectiveCapVolatility": NA,
        })
    for valuation in result.capfloor_valuations:
        trade = trades_by_id[valuation.trade_id]
        for optionlet in valuation.optionlets:
            fixing_date = optionlet.fixing_date
            projected = fixing_date > result.context.asof
            is_cap = trade.option_type == "cap"
            rows.append({
                "#TradeId": trade.trade_id, "Type": "CapFloor",
                "CashflowNo": optionlet.optionlet_no, "LegNo": 0,
                "PayDate": optionlet.pay_date.isoformat(),
                "FlowType": "InterestProjected" if projected else "Interest",
                "Amount": format(optionlet.amount, ".4f"), "Currency": trade.currency,
                "Coupon": _num(optionlet.option_rate),
                "Accrual": _num(optionlet.coupon_accrual),
                "AccrualStartDate": optionlet.coupon_start.isoformat(),
                "AccrualEndDate": optionlet.coupon_end.isoformat(),
                "AccruedAmount": "0", "fixingDate": fixing_date.isoformat(),
                "fixingValue": _num(optionlet.fixing_value) if optionlet.fixing_value is not None else NA,
                "Notional": _num(optionlet.notional),
                "DiscountFactor": _num(optionlet.discount_factor),
                "PresentValue": _num(optionlet.present_value),
                "FXRate(Local-Base)": "1" if trade.currency == result.context.base_currency else NA,
                "PresentValue(Base)": _num(optionlet.present_value) if trade.currency == result.context.base_currency else NA,
                "BaseCurrency": result.context.base_currency,
                "FloorStrike": _num(optionlet.strike) if not is_cap else NA,
                "CapStrike": _num(optionlet.strike) if is_cap else NA,
                "FloorVolatility": _num(optionlet.volatility) if projected and not is_cap else NA,
                "CapVolatility": _num(optionlet.volatility) if projected and is_cap else NA,
                "EffectiveFloorVolatility": NA, "EffectiveCapVolatility": NA,
            })
    order = {trade.trade_id: i for i, trade in enumerate(result.trades)}
    rows.sort(key=lambda row: (order.get(str(row["#TradeId"]), 0), int(row["CashflowNo"])))
    return _csv(FLOW_COLUMNS, rows)


def write_reports(result: PricingResult, output_dir: Path, reports: dict[str, str]) -> None:
    """Render then atomically publish requested reports after validating names.

    Every report is rendered before any final destination is replaced. Temporary
    files are created beside their targets so replacement is atomic on the
    destination filesystem; failures clean up staged files.
    """
    unsupported = set(reports) - {"npv", "cashflow", "flows"}
    if unsupported:
        raise ValueError(f"unsupported report(s): {', '.join(sorted(unsupported))}")
    from ingot.historical_pricing import HistoricalSwapPricingResult
    if isinstance(result, HistoricalSwapPricingResult):
        from .historical_swap import render_historical_swap_reports
        historical = render_historical_swap_reports(result)
    else:
        historical = None
    rendered: dict[Path, str] = {}
    for analytic, filename in reports.items():
        name = Path(filename)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"report filename must stay within output directory: {filename!r}")
        path = Path(output_dir) / name
        if path in rendered:
            raise ValueError(f"multiple reports target the same file: {path}")
        rendered[path] = historical[analytic] if historical is not None else (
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
