"""Deterministic ordinary NPV/cashflow publication for source-bound CCS swaps."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_ordinary_ccs_market import (
    assemble_ordinary_ccs_pricing_market,
)
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.report_inputs.exposure_ccs_ledger import bind_ccs_report_ledger
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import (
    ccs_npv_rows, price_exposure_ccs_ordinary,
)
from ingot.errors import UnsupportedInputError
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report


def price_ordinary_ccs_partition(source: Path, trade_ids: tuple[str, ...]):
    """Price an exact subset of the untouched original book on its pricing role."""
    market = assemble_ordinary_ccs_pricing_market(source, trade_ids=trade_ids)
    root = ET.fromstring(market.source_files["pricingEnginesFile"].read_bytes())
    engines = root.findall("./Product[@type='CrossCurrencySwap']")
    if len(engines) != 1:
        raise UnsupportedInputError("one selected ordinary CCS pricing engine is required")
    engine = engines[0]
    children = [node.tag for node in engine]
    parameters = tuple(engine.findall("./EngineParameters/*"))
    if (engine.attrib != {"type": "CrossCurrencySwap"}
            or len(children) != len(set(children))
            or set(children) - {"Model", "Engine", "ModelParameters", "EngineParameters"}
            or (engine.findtext("Model"), engine.findtext("Engine"))
            != ("DiscountedCashflows", "DiscountingCrossCurrencySwapEngine")
            or engine.findall("./ModelParameters/*")
            or any((node.text or "").strip() for node in engine
                   if node.tag in {"ModelParameters", "EngineParameters"})
            or any(node.attrib for node in engine)
            or any(len(node) for node in engine if node.tag in {"Model", "Engine"})
            or len(parameters) > 1
            or any(p.tag != "Parameter" or p.attrib != {"name": "SensitivityTemplate"}
                   or len(p) for p in parameters)):
        raise UnsupportedInputError("unsupported selected ordinary CCS pricing engine")
    book = compile_exposure_ccs(
        market.source_files["portfolioFile"].read_bytes(),
        market.source_files["conventionsFile"].read_bytes(), trade_ids=trade_ids)
    rows = price_exposure_ccs_ordinary(market, book)
    market.assert_sources_unchanged()
    return rows


def build_ordinary_ccs_pricing_bundle(source: Path, bundle_factory):
    """Build only the explicitly requested deterministic CCS reports."""
    source = Path(source).resolve()
    market = assemble_ordinary_ccs_pricing_market(source)
    active = market.report_request.active_by_name
    npv_request = active["npv"]
    if (npv_request.parameter("additionalResults", "N") or "N").strip().upper() not in {
            "N", "NO", "FALSE", "0"}:
        raise ValueError("ordinary CCS pricing does not support requested additionalResults")
    book = compile_exposure_ccs(
        market.source_files["portfolioFile"].read_bytes(),
        market.source_files["conventionsFile"].read_bytes())
    diagnostic = price_original_exposure_ccs(source, market=market, book=book)
    _, cashflows = bind_ccs_report_ledger(
        diagnostic, book, market.source_files["portfolioFile"].read_bytes(),
        market.asof, market.report_request.base_currency)
    npvs = ccs_npv_rows(market, book, diagnostic)

    reports = {}
    artifacts = []
    npv_name = npv_request.output_file("npv.csv")
    reports[npv_name] = render_ore_npv_report(
        sorted(npvs, key=lambda row: row.trade_id),
        number_format=OreNpvNumberFormat.SOURCE_FIXED)
    artifacts.append({"name": "npv", "analytic": "npv", "requested": True,
                      "status": "COMPLETE", "output_files": (npv_name,),
                      "row_count": len(npvs), "blockers": ()})
    cashflow_request = active.get("cashflow")
    if cashflow_request is not None:
        flows_name = cashflow_request.output_file("flows.csv")
        if flows_name.casefold() == npv_name.casefold():
            raise ValueError("ordinary CCS NPV and cashflow output names collide")
        reports[flows_name] = render_ore_cashflow_report(
            sorted(cashflows, key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED)
        artifacts.append({"name": "cashflows", "analytic": "cashflow", "requested": True,
                          "status": "COMPLETE", "output_files": (flows_name,),
                          "row_count": len(cashflows), "blockers": ()})
    return bundle_factory(
        "ordinary_ccs_pricing", source, tuple(active),
        reports, True,
        "source-bound ordinary CCS pricing role; deterministic NPV and requested cashflows only",
        artifacts)


__all__ = ["build_ordinary_ccs_pricing_bundle", "price_ordinary_ccs_partition"]
