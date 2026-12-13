"""Bounded NPV additionalResults for the ordinary MarketRisk rates/FX slice."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio
from ingot.adapters.report_inputs.exposure_local_swap_reports import _additional
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.domain import FXForward
from ingot.market import compile_cashflow_specs, evaluate_cashflows
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.additional_result_schema import NativeAdditionalResultSet
from ingot.reports.additional_result_serialization import render_native_additional_results


def build_market_risk_additional_results(source: Path) -> str:
    """Serialize a full book of plain swaps and FX forwards from pricing roles.

    MarketRisk's Simulation market config contains sensitivity grids, not the
    Exposure path model. The ordinary pricing market is resolved directly
    from the MarketRisk scope and reused for contractual cashflows and typed
    instrument results. Any unsupported trade or partial source selection
    fails closed.
    """
    source = Path(source).resolve()
    config = parse_npv_report_config(source)
    if not config.active or not config.additional_results:
        raise ValueError("MarketRisk NPV additionalResults is not active")
    # Keep report formatting bounded even though the native XML parser accepts
    # the full signed-Integer range. The serializer deliberately supports at
    # most 1000 fractional digits.
    if config.additional_results_report_precision > 1000:
        raise ValueError("MarketRisk additionalResults precision exceeds the supported 1000-digit limit")
    scope = build_market_risk_rates_fx_scope(source)
    if scope.excluded_trades or not scope.selected_trade_ids:
        raise ValueError("additionalResults requires a complete ordinary Swap/FxForward portfolio")
    if {trade.trade_id for trade in scope.request.portfolio} != set(scope.selected_trade_ids):
        raise ValueError("additionalResults selected trades do not cover the source portfolio")

    market = build_market_risk_cross_currency_market(
        source, scope.request, scope.sensitivity.shifts).market
    specs = compile_cashflow_specs(scope.request, index_overrides=market.index_overrides)
    evaluations = evaluate_cashflows(scope.request, specs, market)
    root = ET.parse(source).getroot()
    setup = root.find("./Setup")
    if setup is None:
        raise ValueError("MarketRisk ORE Setup is required for additionalResults")
    refs = {node.get("name"): (node.text or "").strip()
            for node in setup.findall("./Parameter")}
    input_dir = scope.request.input_dir
    portfolio_path = (input_dir / refs["portfolioFile"]).resolve()
    engine_path = (input_dir / refs["pricingEnginesFile"]).resolve()
    engine_root = ET.parse(engine_path).getroot()
    swap_engines = [node for node in engine_root.findall("./Product")
                    if node.get("type") == "Swap"]
    swap_parameters = (swap_engines[0].findall("./EngineParameters/Parameter")
                       if len(swap_engines) == 1 else ())
    model_parameters = (swap_engines[0].find("./ModelParameters")
                        if len(swap_engines) == 1 else None)
    engine_parameters = (swap_engines[0].find("./EngineParameters")
                         if len(swap_engines) == 1 else None)
    if (len(swap_engines) != 1 or
            (swap_engines[0].findtext("Model"), swap_engines[0].findtext("Engine")) !=
            ("DiscountedCashflows", "DiscountingSwapEngine") or
            (model_parameters is not None and list(model_parameters)) or
            any(row.attrib != {"name": "SensitivityTemplate"}
                or (row.text or "").strip() != "IR_Analytical" for row in swap_parameters) or
            (engine_parameters is not None and len(swap_parameters) != len(engine_parameters))):
        raise ValueError("MarketRisk Swap pricing engine is outside the supported source contract")

    swap_ids = tuple(trade.trade_id for trade in scope.request.portfolio
                     if not isinstance(trade, FXForward))
    source_swaps = None
    if swap_ids:
        source_swaps = compile_ore_term_swap_portfolio(
            portfolio_path, scope.request.fixing_data_file, scope.request.context.asof,
            conventions_file=scope.request.conventions_file, trade_ids=swap_ids)
    result_sets = []
    for trade in (source_swaps.trades if source_swaps else ()):
        source_flows = [item for item in source_swaps.cashflows if item.trade_id == trade.trade_id]
        calculated = []
        for flow in evaluations:
            if flow.trade_id != trade.trade_id or flow.pay_date <= scope.request.context.asof:
                continue
            sign = -1.0 if flow.payer else 1.0
            amount = sign * flow.notional * flow.accrual * flow.coupon
            calculated.append(SimpleNamespace(
                trade_id=flow.trade_id, leg_no=flow.leg_no, accrual_end=flow.accrual_end,
                accrual_start=flow.accrual_start, payment_date=flow.pay_date,
                present_value=amount * flow.discount_factor, notional=flow.notional,
                accrual=flow.accrual, discount_factor=flow.discount_factor,
                amount=amount, coupon=flow.coupon,
            ))
        if not calculated:
            raise ValueError(f"MarketRisk swap {trade.trade_id} has no future cashflows")
        result_sets.append(_additional(
            trade, calculated, source_flows,
            model="DiscountedCashflows", engine="DiscountingSwapEngine"))

    fx_trades = tuple(trade for trade in scope.request.portfolio if isinstance(trade, FXForward))
    if fx_trades:
        from ingot.adapters.report_inputs.exposure_fx_market import _evaluations as eval_fx_forwards
        from ingot.adapters.report_inputs.exposure_fx_manifest import _native_additional_results
        from ingot.adapters.report_inputs.fx_forward_additional_results import (
            populate_fx_forward_additional_results,
        )

        fx_request = replace(
            scope.request, portfolio=fx_trades,
            fx_settlement_dates={trade.trade_id: scope.request.fx_settlement_dates[trade.trade_id]
                                 for trade in fx_trades
                                 if trade.trade_id in scope.request.fx_settlement_dates})
        fx_evaluations = eval_fx_forwards(fx_request, market)
        fx_rows = tuple(populate_fx_forward_additional_results(trade, evaluation, market)
                        for trade, evaluation in zip(fx_trades, fx_evaluations, strict=True))
        result_sets.extend(_native_additional_results(fx_rows, engine_path))
    if {item.trade_id for item in result_sets} != set(scope.selected_trade_ids):
        raise ValueError("typed additionalResults do not cover every selected MarketRisk trade")
    return render_native_additional_results(
        tuple(result_sets), precision=config.additional_results_report_precision)


__all__ = ["build_market_risk_additional_results"]
