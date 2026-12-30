"""Deterministic ordinary NPV/cashflow publication for source-bound CCS swaps."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.market_inputs.ore_ordinary_ccs_market import (
    assemble_ordinary_ccs_pricing_market,
)
from ingot.adapters.ore_setup_overrides import (
    reject_unowned_output_format, reject_unsupported_setup_overrides,
)
from ingot.adapters.ore_exposure_market_types import OrdinaryCCSPricingMarket
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.adapters.report_inputs.exposure_ccs_partition_ordinary import (
    price_exposure_ccs_ordinary,
)
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.ore_request import parse_ore_boolean


def price_ordinary_ccs_partition(source: Path, trade_ids: tuple[str, ...]) -> ExposureOrdinaryRows:
    """Price an exact subset of the untouched original book on its pricing role."""
    market = assemble_ordinary_ccs_pricing_market(source, trade_ids=trade_ids)
    return _price_ordinary_ccs(market, trade_ids)


def _price_ordinary_ccs(
    market: OrdinaryCCSPricingMarket, trade_ids: tuple[str, ...] | None = None,
) -> ExposureOrdinaryRows:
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


def build_ordinary_ccs_pricing_bundle(source: Path, bundle_factory, *, paths: OreRunPaths | None = None):
    """Build only the explicitly requested deterministic CCS reports."""
    source = Path(source).resolve()
    original = source.read_bytes()
    root = ET.fromstring(original)
    reject_unsupported_setup_overrides(root)
    reject_unowned_output_format(root, "ordinary_ccs_pricing")
    request = read_ore_report_request(root)
    active = request.active_by_name
    # Keep the published lane limited to the demonstrated text-loader and
    # pricing controls; do not silently ignore alternate ORE input sources.
    unsupported_setup = set(request.setup_parameters) - {
        "asofDate", "inputPath", "outputPath", "logFile", "logMask",
        "marketDataFile", "fixingDataFile", "implyTodaysFixings",
        "curveConfigFile", "conventionsFile", "marketConfigFile",
        "pricingEnginesFile", "portfolioFile", "observationModel",
        "continueOnError", "calendarAdjustment", "csvSeparator", "reportNaString",
        "csvCommentReportHeader", "baseCurrency",
    }
    if unsupported_setup:
        raise UnsupportedInputError(
            "ordinary CCS pricing does not support Setup controls: "
            + ", ".join(sorted(unsupported_setup)))
    if "npv" not in active or not active.keys() <= {"npv", "cashflow"}:
        raise UnsupportedInputError("ordinary CCS pricing supports only active NPV and cashflow")
    npv_request = active["npv"]
    cashflow_request = active.get("cashflow")
    if (set(npv_request.parameters) - {
            "active", "baseCurrency", "outputFileName", "additionalResults",
            "additionalResultsReportPrecision"}
            or parse_ore_boolean(npv_request.parameter("additionalResults", "N"), "npv/additionalResults")):
        raise UnsupportedInputError("ordinary CCS pricing does not support requested NPV controls")
    if cashflow_request is not None and (
            set(cashflow_request.parameters) - {"active", "outputFileName", "includePastCashflows"}
            or parse_ore_boolean(cashflow_request.parameter("includePastCashflows", "N"),
                                 "cashflow/includePastCashflows")):
        raise UnsupportedInputError("ordinary CCS pricing does not support requested cashflow controls")
    market = assemble_ordinary_ccs_pricing_market(source, paths=paths)
    if market.source_sha256["oreXml"] != sha256(original).hexdigest():
        raise UnsupportedInputError("ordinary CCS request changed during pricing setup")
    rows = _price_ordinary_ccs(market)
    npvs, cashflows = rows.npv, rows.cashflows

    reports = {}
    artifacts = []
    npv_name = npv_request.output_file("npv.csv")
    reports[npv_name] = render_ore_npv_report(
        sorted(npvs, key=lambda row: row.trade_id),
        number_format=OreNpvNumberFormat.SOURCE_FIXED)
    artifacts.append({"name": "npv", "analytic": "npv", "requested": True,
                      "status": "COMPLETE", "output_files": (npv_name,),
                      "row_count": len(npvs), "blockers": ()})
    if cashflow_request is not None:
        flows_name = cashflow_request.output_file("cashflow.csv")
        if flows_name.casefold() == npv_name.casefold():
            raise ValueError("ordinary CCS NPV and cashflow output names collide")
        reports[flows_name] = render_ore_cashflow_report(
            sorted(cashflows, key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED)
        artifacts.append({"name": "cashflows", "analytic": "cashflow", "requested": True,
                          "status": "COMPLETE", "output_files": (flows_name,),
                          "row_count": len(cashflows), "blockers": ()})
    market.assert_sources_unchanged()
    return bundle_factory(
        "ordinary_ccs_pricing", source, tuple(active),
        reports, True,
        "source-bound ordinary CCS pricing role; deterministic NPV and requested cashflows only",
        artifacts)


__all__ = ["build_ordinary_ccs_pricing_bundle", "price_ordinary_ccs_partition"]
