"""Publish only represented ordinary exercise and calibrated model reports."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_exercise_ordinary import build_pricing_market_exercise_reports
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report
from ingot.reports.additional_result_serialization import render_native_additional_results
from ingot.reports.schema import csv_report
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.original_cli_source import _case_root


def pricing_scoped_name(name: str) -> str:
    path = Path(name)
    return path.stem + "_pricing_scoped" + path.suffix


def rates_fx_calibration_name(name: str) -> str:
    path = Path(name)
    return path.stem + "_rates_fx_scoped" + path.suffix


def _artifact(name, analytic, status, files=(), *, blockers=(), unavailable=(), **details):
    return dict(name=name, analytic=analytic, requested=True, status=status,
                output_files=tuple(files), row_count=None, blockers=tuple(blockers),
                unavailable_native_outputs=tuple(unavailable), **details)


def ordinary_exercise_artifacts(run, raw, npv_name, cashflow_name, additional, publish):
    """Independent source pricing; simulation exclusions do not bound ordinary pricing."""
    try:
        result = build_pricing_market_exercise_reports(run.source.assembly)
    except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
        ordinary_blockers = (f"Selected pricing-market computation: {exc}",)
        result = None
    else:
        ordinary_blockers = tuple(f"{tid}: {reason}" for tid,reason in result.excluded.items())
    artifacts = []
    request = read_ore_report_request(ET.fromstring(raw)).active_by_name
    for analytic, name, rows, render in (
        ("npv", npv_name, result.npv if result else (),
         lambda rows: render_ore_npv_report(rows, number_format=OreNpvNumberFormat.SOURCE_FIXED)),
        ("cashflow", cashflow_name, result.cashflows if result else (),
         lambda rows: render_ore_cashflow_report(rows, number_format=OreCashflowNumberFormat.SOURCE_FIXED)),
    ):
        if name is None:
            continue
        if (analytic == "cashflow"
                and request[analytic].parameter("includePastCashflows", "N").upper() != "N"):
            artifacts.append(_artifact(analytic, analytic, "UNSUPPORTED",
                unavailable=(name,), blockers=("Requested past cashflows are outside this lane.",)))
            continue
        full = bool(result and result.npv and not result.excluded)
        available = full or bool(rows)
        filename = name if full else pricing_scoped_name(name)
        if available:
            publish(filename, render(rows), configured_native=full)
        artifacts.append(_artifact(analytic, analytic,
            "COMPLETE" if full else "PARTIAL" if available else "UNSUPPORTED",
            (filename,) if available else (), unavailable=() if full else (name,),
            blockers=ordinary_blockers, computed_row_count=len(rows),
            pricing_market="pricing", strict_parity_claim=False))
    if additional:
        name = "additional_results.csv"
        filename = pricing_scoped_name(name)
        available = bool(result and result.additional_results)
        blockers = ("Only the represented European pricing engine and premium fields "
                    "are computed; numerical option engine and broader trade metadata remain absent.",
                    *ordinary_blockers)
        if available:
            precision = parse_npv_report_config(raw.decode("utf-8")).additional_results_report_precision
            publish(filename, render_native_additional_results(result.additional_results, precision=precision))
        artifacts.append(_artifact("additional_results", "npv",
            "PARTIAL" if available else "UNSUPPORTED", (filename,) if available else (),
            unavailable=(name,), blockers=blockers, pricing_market="pricing",
            strict_parity_claim=False))
    return artifacts


def render_rates_fx_parameters(spec) -> str:
    """Computed cross-asset marginal parameters, not whole-model native XML."""
    rows = []
    def points(factor, parameter, times, values):
        for start, value in zip((0., *times), values, strict=True):
            rows.append((factor, parameter, format(start, ".17g"), format(value, ".17g")))
    for currency, params in spec.rate_params:
        factor = f"IR:{currency}"
        points(factor, "alpha", params.alpha_times, params.alpha_values)
        points(factor, "kappa", params.kappa_times, params.kappa_values)
        points(factor, "shift", (), (params.shift,))
        points(factor, "scaling", (), (params.scaling,))
    for factor in spec.fx_factors:
        points(f"FX:{factor.pair}", "sigma", factor.sigma_times, factor.sigma_values)
    return csv_report(("Factor", "Parameter", "StartTime", "Value"), rows)


def scoped_calibration_artifact(run, raw, name, publish):
    try:
        root = ET.fromstring(raw)
        config = read_ore_report_request(root).active_by_name["calibration"].parameter("configFile")
        assembly = run.source.assembly
        if not config:
            raise ValueError("calibration analytic requires its selected configFile")
        params = {node.get("name"): (node.text or "").strip()
                  for node in root.findall("./Setup/Parameter")}
        input_dir = Path(params.get("inputPath") or "Input")
        if not input_dir.is_absolute():
            input_dir = _case_root(assembly.entrypoint) / input_dir
        target = (input_dir / config).resolve()
        if target != assembly.source_files["simulationFile"]:
            raise ValueError("distinct calibration configFile is outside this shared model report lane")
        calibrated = run.source.calibrated_run.pricing_market
        content = render_rates_fx_parameters(calibrated.spec)
        omitted = run.source.projection.omitted_factors
    except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
        return _artifact("calibration", "calibration", "UNSUPPORTED",
                         unavailable=(name,), blockers=(str(exc),))
    filename = rates_fx_calibration_name(name)
    publish(filename, content)
    return _artifact("calibration", "calibration", "PARTIAL", (filename,),
                     unavailable=(name,), omitted_factors=omitted,
                     blockers=("Actual calibrated rates/FX parameter schedules are published; "
                               "whole cross-asset native model XML is not represented.",))
