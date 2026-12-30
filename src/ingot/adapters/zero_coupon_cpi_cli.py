"""Public CLI selection and report construction for zero-coupon CPI pricing."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.original_cli_source import _portfolio_root
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.market_risk_zero_coupon_cpi import (
    is_zero_coupon_cpi_swap,
    price_market_risk_ordinary_zero_coupon_cpi,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report


def is_zero_coupon_cpi_portfolio(source: Path, root: ET.Element, *, paths: OreRunPaths | None = None) -> bool:
    """Return whether every trade in the resolved portfolio is a supported CPI pair."""
    portfolio = _portfolio_root(source, root, paths=paths)
    trades = () if portfolio is None else tuple(portfolio.findall("./Trade"))
    return bool(trades) and all(is_zero_coupon_cpi_swap(trade) for trade in trades)


def build_zero_coupon_cpi_bundle(source: Path, bundle_factory) -> object:
    """Build deterministic NPV and cashflow outputs for the narrow CPI route."""
    root = ET.parse(source).getroot()
    request = read_ore_report_request(root)
    if set(request.active_by_name) != {"npv", "cashflow"}:
        raise UnsupportedInputError("zero-coupon CPI CLI route supports only NPV and cashflow analytics")
    portfolio = _portfolio_root(source, root)
    trades = () if portfolio is None else tuple(portfolio.findall("./Trade"))
    trade_ids = tuple(trade.get("id") or "" for trade in trades)
    if not trades or any(not is_zero_coupon_cpi_swap(trade) for trade in trades):
        raise UnsupportedInputError("zero-coupon CPI CLI route requires only supported redemption-pair trades")
    rows = price_market_risk_ordinary_zero_coupon_cpi(source, trade_ids=trade_ids)
    npv_request = request.active_by_name["npv"]
    flow_request = request.active_by_name["cashflow"]
    npv_file = npv_request.output_file("npv.csv")
    flow_file = flow_request.output_file("flows.csv")
    if npv_file.casefold() == flow_file.casefold():
        raise UnsupportedInputError("zero-coupon CPI NPV and cashflow filenames collide")
    reports = {
        npv_file: render_ore_npv_report(
            sorted(rows.npv, key=lambda row: row.trade_id),
            number_format=OreNpvNumberFormat.SOURCE_FIXED),
        flow_file: render_ore_cashflow_report(
            sorted(rows.cashflows, key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED),
    }
    artifacts = tuple({
        "name": f"analytic_output:{analytic}/{filename}",
        "analytic": analytic, "requested": True, "status": "COMPLETE",
        "output_files": (filename,), "row_count": count, "blockers": (),
    } for analytic, filename, count in (
        ("npv", npv_file, len(rows.npv)), ("cashflow", flow_file, len(rows.cashflows))))
    return bundle_factory(
        "zero_coupon_cpi_deterministic", source, tuple(request.active_by_name), reports, True,
        "selected discount and zero-inflation curves; one fixed/CPI redemption pair", artifacts)
