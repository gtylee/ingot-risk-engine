"""Orchestration boundary for one supported ORE-compatible request.

The engine owns layer ordering and report publication, not numerical
conventions. It completes validation and valuation before asking the report
layer to expose generated files.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.capfloor import CapFloorMarket, price_capfloor, strip_normal_optionlets
from ingot.domain import CapFloorTrade, PricingResult, TradeValuation
from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
from ingot.market import (compile_capfloor_contracts, compile_cashflow_specs,
                           evaluate_cashflows,
                           CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD)
from ingot.pricing import price
from ingot.reports.ore_csv import write_reports


def _trade_coupon_projection(ore_xml: Path) -> str:
    """ORE defaults trade Ibor coupons to at-par unless setup opts out."""
    root = ET.parse(ore_xml).getroot()
    values = [(node.text or "").strip() for node in
              root.findall("./Setup/Parameter[@name='useAtParCouponsTrades']")]
    accepted_true = {"Y", "YES", "TRUE", "True", "true", "1"}
    accepted_false = {"N", "NO", "FALSE", "False", "false", "0"}
    if len(values) > 1 or (values and values[0] not in accepted_true | accepted_false):
        raise ValueError("unsupported useAtParCouponsTrades setting")
    at_par = not values or values[0] in accepted_true
    return CONTRACTUAL_PERIOD_FORWARD if at_par else NAMED_INDEX_FORWARD


def run(ore_xml: Path):
    """Parse, compile, price and report one request.

    Parsing/compilation/pricing complete before any report is written, so an
    unsupported or invalid request cannot leave misleading partial outputs.
    Linear cashflows and cap/floor optionlets share the built market but use
    separate typed valuation paths before they are combined into one result.
    """
    from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract
    if requires_fixing_aware_swap_contract(Path(ore_xml)):
        from ingot.adapters.ore_swap_pricing import price_configured_eur_swaps
        result = price_configured_eur_swaps(Path(ore_xml))
        write_reports(result, result.request.output_dir, result.request.reports)
        return result
    request = read_request(Path(ore_xml))
    snapshot = load_market_snapshot(request)
    built_market = build_source_bound_market(request, snapshot)
    specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
    flows = evaluate_cashflows(request, specs, built_market,
                               projection_mode=_trade_coupon_projection(Path(ore_xml)))
    linear_trades = tuple(t for t in request.portfolio if not isinstance(t, CapFloorTrade))
    linear_result = price(request.context, linear_trades, flows, built_market)

    capfloor_trades = tuple(t for t in request.portfolio if isinstance(t, CapFloorTrade))
    capfloor_values = ()
    if capfloor_trades:
        calibration_specs = capfloor_calibration_specs(request)
        surfaces = {}
        provenance = {}
        for index, spec in calibration_specs.items():
            market = strip_normal_optionlets(snapshot, built_market, spec)
            surfaces.update(market.surfaces)
            provenance.update(market.provenance)
        capfloor_market = CapFloorMarket(surfaces, provenance)
        contracts = compile_capfloor_contracts(
            request.context, capfloor_trades, index_overrides=snapshot.index_overrides)
        capfloor_values = tuple(price_capfloor(request.context, contract, built_market, capfloor_market)
                                for contract in contracts)

    npvs = dict(linear_result.npvs)
    valuations = list(linear_result.valuations)
    for trade, value in zip(capfloor_trades, capfloor_values):
        npvs[trade.trade_id] = value.npv_base
        notional_fx = 1.0 if trade.currency == request.context.base_currency else built_market.fx_spots_asof.get((trade.currency, request.context.base_currency))
        if notional_fx is None:
            inverse = built_market.fx_spots_asof.get((request.context.base_currency, trade.currency))
            notional_fx = (1.0 / inverse) if inverse is not None else None
        if notional_fx is None:
            raise ValueError(f"missing as-of FX spot {trade.currency}/{request.context.base_currency}")
        contract = next(c for c in contracts if c.trade_id == trade.trade_id)
        valuations.append(TradeValuation(
            trade.trade_id, value.npv_local, value.currency, value.npv_base,
            trade.notional, trade.currency, trade.notional * notional_fx,
            max(row.pay_date for row in contract.optionlets),
        ))
    result = PricingResult(request.context, request.portfolio, linear_result.cashflows,
                           npvs, tuple(valuations), tuple(capfloor_values))
    write_reports(result, request.output_dir, request.reports)
    return result
