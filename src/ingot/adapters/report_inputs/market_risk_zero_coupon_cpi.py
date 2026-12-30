"""Ordinary NPV and future-flow rows for the bounded zero-coupon CPI product."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_zero_coupon_cpi import build_source_zero_coupon_cpi_trades
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.adapters.report_inputs.market_risk_inflation_ordinary import _envelope
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.source_binding import bind_source_file
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.reports.ore_request import parse_ore_boolean
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.products.zero_coupon_cpi import price_zero_coupon_cpi


def is_zero_coupon_cpi_swap(node: ET.Element) -> bool:
    """Classify by raw leg types and require the dedicated product pair."""
    legs = node.findall("./SwapData/LegData")
    return (node.findtext("TradeType") == "Swap" and len(legs) == 2
            and sorted((leg.findtext("LegType") or "").strip() for leg in legs)
            == ["CPI", "ZeroCouponFixed"])


def price_market_risk_ordinary_zero_coupon_cpi(
    source: Path, *, trade_ids: tuple[str, ...],
) -> ExposureOrdinaryRows:
    """Value source-bound zero-coupon CPI trades into ordinary NPV/flow rows."""
    entry = bind_source_file(source, "zero-coupon CPI ORE entrypoint")
    root = ET.fromstring(entry.contents)
    setup = _parameters(root.find("./Setup"), "Setup")
    request = read_ore_report_request(root)
    npv = request.active_by_name.get("npv")
    flow = request.active_by_name.get("cashflow")
    if (npv is None or parse_ore_boolean(npv.parameter("additionalResults") or "N", "npv/additionalResults")
            or (flow is not None and (
                parse_ore_boolean(flow.parameter("includePastCashflows") or "N", "cashflow/includePastCashflows")
                or flow.parameter("baseCurrency", "") not in {"", npv.parameter("baseCurrency", "")}))):
        raise UnsupportedInputError("zero-coupon CPI requires ordinary NPV and future same-base cashflows")
    if (any(setup.get(name) for name in (
            "calendarAdjustment", "currencyConfiguration", "referenceDataFile", "fixingCutOffDate",
            "fixingCutoff", "marketDataLoaderInput", "marketDataLoaderOutput",
            "ignoreFixingLead", "ignoreFixingLag"))
            or any(parse_ore_boolean(setup.get(name) or "N", name) for name in (
                "includeTodaysCashFlows", "includeReferenceDateEvents", "eomInflationFixings",
                "useMarketDataFixings", "enrichIndexFixings"))
            or not parse_ore_boolean(setup.get("allFixings") or "Y", "allFixings")):
        raise UnsupportedInputError("unrepresented zero-coupon CPI setup/fixing controls")
    input_dir = OreRunPaths.bind(entry.path, root).input_dir
    portfolio_source = bind_source_file(_safe_input_file(
        input_dir, setup.get("portfolioFile", ""), "selected portfolio"), "selected portfolio")
    portfolio = ET.fromstring(portfolio_source.contents)
    by_id = {node.get("id"): node for node in portfolio.findall("./Trade")}
    if (portfolio.tag != "Portfolio" or len(by_id) != len(portfolio) or not all(by_id)
            or not trade_ids or len(set(trade_ids)) != len(trade_ids)
            or any(key not in by_id or not is_zero_coupon_cpi_swap(by_id[key]) for key in trade_ids)):
        raise UnsupportedInputError("zero-coupon CPI report partition differs from source trades")
    envelopes = {key: _envelope(by_id[key]) for key in trade_ids}
    built = build_source_zero_coupon_cpi_trades(
        entry.path, trade_ids=trade_ids, expected_entry_sha256=entry.sha256,
        expected_portfolio_sha256=portfolio_source.sha256)
    npvs, cashflows = [], []
    for source_trade in sorted(built, key=lambda row: row.contract.trade_id):
        contract, market = source_trade.contract, source_trade.market
        price = price_zero_coupon_cpi(contract, market)
        if not price.cashflows or any(row.payment_date <= market.asof for row in price.cashflows):
            raise UnsupportedInputError("zero-coupon CPI report requires future redemption flows")
        fx = market.local_to_base_fx
        counterparty, netting = envelopes[price.trade_id]
        maturity = max(row.payment_date for row in price.cashflows)
        maturity_time = _maturity_time(market.asof, maturity)
        npvs.append(OreNpvReportRow(
            price.trade_id, "Swap", maturity, maturity_time, price.npv,
            price.currency, price.npv * fx, market.base_currency,
            contract.notional, price.currency, contract.notional * fx,
            netting, counterparty))
        for row in price.cashflows:
            cashflows.append(OreCashflowReportRow(
                trade_id=row.trade_id, trade_type="Swap", cashflow_no=1,
                leg_no=row.leg_number - 1, payment_date=row.payment_date,
                flow_type=row.flow_type, amount=row.signed_amount, currency=row.currency,
                coupon=row.coupon_rate, accrual=row.accrual_fraction,
                accrual_start=row.accrual_start, accrual_end=row.accrual_end,
                accrued_amount=0.0 if row.leg_number == 1 else None,
                fixing_date=row.fixing_date, fixing_value=row.fixing_value,
                notional=row.notional, discount_factor=row.discount_factor,
                present_value=row.signed_npv, fx_rate_local_to_base=fx,
                present_value_base=row.signed_npv * fx,
                base_currency=market.base_currency))
    if any(bind_source_file(bound.path, "zero-coupon CPI source") != bound
           for bound in (entry, portfolio_source)):
        raise UnsupportedInputError("zero-coupon CPI source changed before reporting")
    return ExposureOrdinaryRows(tuple(npvs), tuple(cashflows))
