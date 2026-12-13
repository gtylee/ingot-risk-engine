"""Native live FX NPV, expected-flow and additional-result report rows."""
from __future__ import annotations

from dataclasses import replace
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.report_inputs.exposure_fx_source import _market_fx_to_base, _source_fx_options
from ingot.reports.additional_result_serialization import (
    ADDITIONAL_RESULTS_FILENAME, render_configured_additional_results,
)
from ingot.reports.ore_cashflow import (
    OreCashflowNumberFormat, OreCashflowReportRow, render_ore_cashflow_report,
)
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.additional_result_schema import (
    NativeAdditionalResult, NativeAdditionalResultSet, _PRODUCTS,
)


def build_native_fx_ordinary_reports(manifest, config, request, market, engine_file):
    """Render native live portfolio rows from already-priced FX populations.

    The earlier bounded deterministic manifest deliberately retained event-date
    diagnostics. Actual original ORE publication excludes instruments whose
    option and premium cashflows have all matured. It uses the sold-currency
    option notional and scales unit option cashFlowResults to the trade's
    expected payoff and discounted present value.
    """
    options, _ = _source_fx_options(request)
    terms = {value.trade_id: value for value in options}
    npv_rows, cashflows = [], []
    live = set()
    # ORE ReportWriter walks the portfolio's ordered TradeId map. Keep this
    # a view for ordinary NPV/cashflow publication; within each trade use
    # the original engine order (including an expected flow before premium).
    for row in sorted(manifest.npv_rows, key=lambda row: row.trade_id):
        if row.maturity <= request.context.asof:
            continue
        live.add(row.trade_id)
        option = terms.get(row.trade_id)
        if option is not None:
            notional = option.sold_amount
            currency = option.sold_currency
            conversion = _market_fx_to_base(market, currency)
            row = replace(row, notional=notional, notional_currency=currency,
                          notional_base=notional*conversion)
        npv_rows.append(row)
        for leg, flow in enumerate(manifest.cashflow_results[row.trade_id]):
            if option is None:
                amount, currency, kind = flow.amount, flow.currency, "Notional"
            else:
                # Engine CashFlowResults are the unit expected payoff; the
                # native trade multiplies by bought notional and pays sold ccy.
                if flow.currency or leg != 0:
                    raise ValueError("unexpected FX option expected-flow source shape")
                amount = flow.amount * option.bought_amount * option.position
                currency, kind = option.sold_currency, "ExpectedFlow"
            discount = float(market.discount_curves[currency].discount(
                ql.Date.from_date(flow.pay_date)))
            conversion = _market_fx_to_base(market, currency)
            present = amount * discount
            cashflows.append(OreCashflowReportRow(
                row.trade_id, row.trade_type, 1, leg, flow.pay_date, kind,
                amount, currency, None, None, None, None, None, None, None,
                None, discount, present, conversion, present*conversion,
                row.base_currency,
            ))
        if option is not None and option.premium_amount and option.premium_pay_date is not None:
            if option.premium_pay_date > request.context.asof:
                currency = option.premium_currency or option.sold_currency
                pay_date = option.premium_pay_date
                amount = -option.position * option.premium_amount
                discount = float(market.discount_curves[currency].discount(ql.Date.from_date(pay_date)))
                conversion = _market_fx_to_base(market, currency)
                present = amount * discount
                cashflows.append(OreCashflowReportRow(
                    row.trade_id, row.trade_type, 1, 0, pay_date, "Premium",
                    amount, currency, None, None, None, None, None, None, None,
                    None, discount, present, conversion, present*conversion,
                    row.base_currency,
                ))
    reports = {
        config.resolved_output_file_name: render_ore_npv_report(
            npv_rows, number_format=OreNpvNumberFormat.SOURCE_FIXED),
    }
    if config.additional_results:
        engine_root = ET.fromstring(engine_file.read_bytes())
        typed = []
        for item in manifest.additional_result_rows:
            if item.trade_id not in live:
                continue
            candidates = [node for node in engine_root.findall("./Product")
                          if node.get("type") == item.product]
            if len(candidates) != 1 or candidates[0].findtext("Engine") != item.engine:
                raise ValueError("native FX pricing-engine metadata differs from priced terms")
            model = (candidates[0].findtext("Model") or "").strip()
            if not model:
                raise ValueError("selected FX pricing model is missing")
            _engine, trade_types, instrument_types, *_ = _PRODUCTS[item.product]
            trade_data = {key: NativeAdditionalResult(trade_types[key], value)
                          for key,value in item.trade_data.items()}
            if "valueDate" in trade_data:
                trade_data["valueDate"] = NativeAdditionalResult(
                    "string", item.trade_data["valueDate"].isoformat())
            trade_data.update({
                "PricingConfigEngine": NativeAdditionalResult("string", item.engine),
                "PricingConfigModel": NativeAdditionalResult("string", model),
                "PricingConfigProductType": NativeAdditionalResult("string", item.product),
            })
            instrument = {key: NativeAdditionalResult(instrument_types[key], value)
                          for key, value in item.instrument_results.items()}
            typed.append(NativeAdditionalResultSet(
                item.trade_id, trade_data, instrument, item.multiplier))
        reports[ADDITIONAL_RESULTS_FILENAME] = render_configured_additional_results(config, typed)
    reports.update({name: content for name, content in manifest.reports.items()
                    if name not in reports})
    return reports, render_ore_cashflow_report(
        cashflows, number_format=OreCashflowNumberFormat.SOURCE_FIXED), live
