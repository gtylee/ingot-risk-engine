"""Publish coupon-only CPI/YoY swap rows from the ordinary source pricing role."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_inflation_market import build_source_inflation_portfolio
from ingot.adapters.ore_swap_portfolio import _text
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.market_risk_scope import _parameters, _safe_input_file
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


_DEFAULT_FALSE = {"", "N", "NO", "FALSE", "0"}


def is_coupon_inflation_swap(node: ET.Element) -> bool:
    """Classify from raw leg types, never trade names or a default currency."""
    return (node.findtext("TradeType") == "Swap"
            and any((leg.text or "").strip() in {"CPI", "YY"}
                    for leg in node.findall("./SwapData/LegData/LegType")))


def _envelope(node: ET.Element) -> tuple[str, str]:
    envelope = node.findall("Envelope")
    if (set(node.attrib) != {"id"} or len(node) != 3
            or {item.tag for item in node} != {"Envelope", "TradeType", "SwapData"}
            or len(envelope) != 1 or envelope[0].attrib):
        raise UnsupportedInputError("unrepresented ordinary inflation trade or envelope structure")
    envelope = envelope[0]
    names = [child.tag for child in envelope]
    if (len(set(names)) != len(names)
            or set(names) - {"CounterParty", "NettingSetId", "AdditionalFields"}
            or any(child.attrib or len(child) for child in envelope)
            or (envelope.findtext("AdditionalFields") or "").strip()):
        raise UnsupportedInputError("ordinary inflation envelope overrides are unsupported")
    return _text(envelope, "CounterParty"), _text(envelope, "NettingSetId")


def _swap_engine(path: Path):
    engines = bind_source_file(path, "ordinary inflation pricing engines")
    nodes = ET.fromstring(engines.contents).findall("./Product[@type='Swap']")
    if len(nodes) != 1:
        raise UnsupportedInputError("one ordinary inflation pricing engine is required")
    engine = nodes[0]
    names = [child.tag for child in engine]
    parameters = engine.findall("./EngineParameters/*")
    if (engine.attrib != {"type": "Swap"} or len(set(names)) != len(names)
            or set(names) - {"Model", "Engine", "ModelParameters", "EngineParameters"}
            or (engine.findtext("Model"), engine.findtext("Engine"))
            != ("DiscountedCashflows", "DiscountingSwapEngine")
            or engine.findall("./ModelParameters/*")
            or any(child.attrib for child in engine)
            or any((child.text or "").strip() for child in engine
                   if child.tag in {"ModelParameters", "EngineParameters"})
            or any(len(child) for child in engine if child.tag in {"Model", "Engine"})
            or len(parameters) > 1
            or any(child.tag != "Parameter" or child.attrib != {"name": "SensitivityTemplate"}
                   or len(child) for child in parameters)):
        raise UnsupportedInputError("unrepresented ordinary inflation pricing engine controls")
    return engines


def price_market_risk_ordinary_inflation(
    source: Path, *, trade_ids: tuple[str, ...],
) -> ExposureOrdinaryRows:
    """Produce typed, source-bound ordinary rows without running any sensitivity.

    The supported valuation is the existing CPI/YoY + term-IBOR product. Only
    future cashflow output is represented; no source overrides or alternate
    reporting conventions are inferred here.
    """
    entry = bind_source_file(source, "ordinary inflation ORE entrypoint")
    root = ET.fromstring(entry.contents)
    setup = _parameters(root.find("./Setup"), "Setup")
    active = read_ore_report_request(root).active_by_name
    npv = active.get("npv")
    flow = active.get("cashflow")
    if (npv is None or npv.parameter("additionalResults", "N").upper() not in _DEFAULT_FALSE
            or (flow is not None and (
                flow.parameter("includePastCashflows", "N").upper() not in _DEFAULT_FALSE
                or flow.parameter("baseCurrency", "") not in {"", npv.parameter("baseCurrency", "")}))):
        raise UnsupportedInputError("ordinary inflation requires ordinary NPV and future, same-base cashflows")
    if (any(setup.get(name) for name in (
            "calendarAdjustment", "currencyConfiguration", "referenceDataFile", "fixingCutOffDate",
            "fixingCutoff", "marketDataLoaderInput", "marketDataLoaderOutput",
            "ignoreFixingLead", "ignoreFixingLag"))
            or any(setup.get(name, "").upper() not in _DEFAULT_FALSE for name in (
                "includeTodaysCashFlows", "includeReferenceDateEvents", "eomInflationFixings",
                "useMarketDataFixings", "enrichIndexFixings"))
            or setup.get("allFixings", "Y").upper() not in {"Y", "YES", "TRUE", "1"}):
        raise UnsupportedInputError("unrepresented ordinary inflation setup/fixing controls")
    case = entry.path.parent.parent if entry.path.parent.name.lower() == "input" else entry.path.parent
    input_dir = (case / setup.get("inputPath", "Input")).resolve()
    portfolio = bind_source_file(_safe_input_file(
        input_dir, setup.get("portfolioFile", ""), "selected portfolio"), "selected portfolio")
    engines = _swap_engine(_safe_input_file(
        input_dir, setup.get("pricingEnginesFile", ""), "selected pricing engines"))
    raw = ET.fromstring(portfolio.contents)
    trades = {node.get("id"): node for node in raw.findall("./Trade")}
    if (raw.tag != "Portfolio" or len(trades) != len(raw) or not all(trades)
            or not trade_ids or len(trade_ids) != len(set(trade_ids))
            or any(not key or key not in trades or not is_coupon_inflation_swap(trades[key])
                   for key in trade_ids)):
        raise UnsupportedInputError("ordinary inflation partition differs from selected source trades")
    envelopes = {key: _envelope(trades[key]) for key in trade_ids}

    market = build_source_inflation_portfolio(
        entry.path, market_role="pricing", include_all_selected_curves=False, trade_ids=trade_ids)
    if (market.source_hashes["ore_xml"] != entry.sha256
            or market.source_hashes["portfolioFile"] != portfolio.sha256
            or market.source_hashes["pricingEnginesFile"] != engines.sha256
            or market.market_role != "pricing"):
        raise UnsupportedInputError("ordinary inflation source changed during market assembly")

    npvs, rows = [], []
    for trade in sorted(market.trades, key=lambda trade: trade.contract.trade_id):
        value = trade.price()
        flows = value.cashflows
        if not flows or any(row.payment_date == market.asof for row in flows):
            raise UnsupportedInputError("ordinary inflation same-day or missing flows are unsupported")
        remaining = tuple(row for row in flows if not row.settled)
        if not remaining:
            raise UnsupportedInputError("ordinary inflation swap has no remaining payable flows")
        fx = trade.local_to_base_fx
        counterparty, netting_set = envelopes[value.trade_id]
        maturity = max(row.payment_date for row in flows)
        # ORE's same-currency Swap::notional uses the first notional-bearing
        # leg and the first coupon whose accrual has not ended, not payment.
        notional = next((row.notional for row in flows
                         if row.leg_number == 1 and row.accrual_end > market.asof), 0.0)
        npvs.append(OreNpvReportRow(
            trade_id=value.trade_id, trade_type="Swap", maturity=maturity,
            maturity_time=_maturity_time(market.asof, maturity),
            npv_local=value.npv, npv_currency=value.currency, npv_base=value.npv * fx,
            base_currency=market.base_currency, notional=notional, notional_currency=value.currency,
            notional_base=notional * fx, netting_set=netting_set, counterparty=counterparty))
        for row in remaining:
            rows.append(OreCashflowReportRow(
                trade_id=value.trade_id, trade_type="Swap", cashflow_no=row.coupon_number,
                leg_no=row.leg_number - 1, payment_date=row.payment_date, flow_type=row.flow_type,
                amount=row.signed_amount, currency=row.currency, coupon=row.coupon_rate,
                accrual=row.accrual_fraction, accrual_start=row.accrual_start,
                # The native CSV prints a zero accrued amount without a
                # sign. The typed ledger retains the original signed value.
                accrual_end=row.accrual_end, accrued_amount=row.signed_accrued_amount or 0.0,
                fixing_date=row.fixing_date, fixing_value=row.fixing_value, notional=row.notional,
                discount_factor=row.discount_factor, present_value=row.signed_npv,
                fx_rate_local_to_base=fx, present_value_base=row.signed_npv * fx,
                base_currency=market.base_currency))
    if any(bind_source_file(bound.path, "ordinary inflation input") != bound
           for bound in (entry, portfolio, engines)):
        raise UnsupportedInputError("ordinary inflation source changed during report preparation")
    return ExposureOrdinaryRows(tuple(npvs), tuple(rows))
