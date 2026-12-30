"""Request-owned calibration companions for the ordinary CLI publisher."""
from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.source_calibration_stage import (
    CalibrationReportStage, stage_pricing_scope_calibration_reports,
)
from ingot.adapters.report_inputs.source_calibration_reports import CALIBRATION_COVERAGE_FILENAME
from ingot.engine import EngineCapabilityStatus
from ingot.reports.publication import publish_report_files
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_request import OreReportRequest

SCOPED_CALIBRATION_FILENAME = "todaysmarketcalibration_rates_scoped.csv"
SCOPED_HELPER_CASHFLOWS_FILENAME = "todaysmarketcalibration_cashflows_rates_scoped.csv"


def parameter_values(parent: ET.Element, label: str) -> dict[str, str]:
    if any(child.tag != "Parameter" for child in parent):
        raise ValueError(f"cannot safely plan unrecognized {label} output configuration")
    values: dict[str, str] = {}
    for node in parent.findall("./Parameter"):
        name = node.get("name")
        if not name or name in values or node.attrib != {"name": name} or list(node):
            raise ValueError(f"cannot safely plan malformed {label} parameters")
        values[name] = (node.text or "").strip()
    return values


def stage_cli_calibration(ore_xml: Path, dispatch, *, log_name: str, paths: OreRunPaths | None = None) -> CalibrationReportStage | None:
    """Stage source-owned yield companions only for the generic ordinary route."""
    if dispatch.status is not EngineCapabilityStatus.NOT_APPLICABLE:
        return None
    stage = stage_pricing_scope_calibration_reports(
        ore_xml, paths=paths,
        owned_report_names=("ingot_original_report_manifest.json", log_name,
                            SCOPED_CALIBRATION_FILENAME,
                            SCOPED_HELPER_CASHFLOWS_FILENAME,
                            CALIBRATION_COVERAGE_FILENAME),
    )
    return None if stage.status == "NOT_REQUESTED" else stage


def calibration_output_names(stage: CalibrationReportStage | None) -> tuple[str, ...]:
    if stage is None:
        return ()
    if stage.status == "STAGED":
        return (SCOPED_CALIBRATION_FILENAME, SCOPED_HELPER_CASHFLOWS_FILENAME,
                CALIBRATION_COVERAGE_FILENAME)
    return (CALIBRATION_COVERAGE_FILENAME,)


def stage_ordinary_cli_calibration(ore_xml: Path, root: ET.Element, dispatch,
                                   *, isolated_calendar: bool, paths: OreRunPaths | None = None) -> CalibrationReportStage | None:
    """Stage companions from the ordinary CLI's validated Setup/Logging blocks."""
    if isolated_calendar:
        return None
    setup_block = root.find("./Setup")
    if setup_block is None:
        raise ValueError("cannot safely plan ordinary outputs without one Setup block")
    setup = parameter_values(setup_block, "Setup")
    logging_block = root.find("./Logging")
    log_name = (parameter_values(logging_block, "Logging").get("logFile")
                if logging_block is not None else None)
    return stage_cli_calibration(ore_xml, dispatch,
                                 log_name=log_name or setup.get("logFile") or "log.txt", paths=paths)


def ordinary_report_mapping(root: ET.Element,
                            request: OreReportRequest | None = None) -> dict[str, str]:
    """Return the active ordinary analytic-to-filename mapping."""
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    request = request or read_ore_report_request(root)
    return {name: analytic.output_file("npv.csv" if name == "npv" else "flows.csv")
            for name, analytic in request.active_by_name.items()}


def publish_ordinary_with_calibration(result, root: ET.Element, output_dir: Path,
                                      stage: CalibrationReportStage, *,
                                      report_only_cashflows: tuple[OreCashflowReportRow, ...] = ()) -> None:
    """Atomically publish priced outputs and truthful scoped-calibration evidence."""
    from ingot.reports.ore_csv import render_report_contents
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    report_request = read_ore_report_request(root)
    if (stage.status == "STAGED"
            and (report_request.csv_separator != ","
                 or report_request.report_na_string != "#N/A")):
        raise ValueError(
            "custom CSV Setup formatting is not applied to scoped calibration companion reports")
    rendered = render_report_contents(
        result, ordinary_report_mapping(root, report_request),
        report_only_cashflows=tuple(report_only_cashflows),
        csv_separator=report_request.csv_separator,
        report_na_string=report_request.report_na_string)
    if stage.status == "STAGED":
        rendered[SCOPED_CALIBRATION_FILENAME] = stage.files["todaysmarketcalibration.csv"]
        rendered[SCOPED_HELPER_CASHFLOWS_FILENAME] = stage.files[
            "todaysmarketcalibration_cashflows.csv"]
    rendered[CALIBRATION_COVERAGE_FILENAME] = calibration_coverage(stage)
    publish_report_files({Path(output_dir) / name: content
                          for name, content in rendered.items()})


def publish_staged_ordinary(result, root: ET.Element, output_dir: Path,
                            stage: CalibrationReportStage | None, *,
                            report_only_cashflows: tuple[OreCashflowReportRow, ...] = ()) -> None:
    if stage is not None:
        publish_ordinary_with_calibration(
            result, root, output_dir, stage,
            report_only_cashflows=report_only_cashflows)


def calibration_coverage(stage: CalibrationReportStage) -> str:
    return json.dumps({
        "scope": "source-selected pricing-role nominal yield objects",
        "status": stage.status,
        "source_sha256": dict(stage.source_hashes),
        "curves": [dict(row) for row in stage.coverage],
        "whole_market_calibration_complete": False,
        "blockers": list(stage.blockers) or [
            "selected pricing-role yield objects only; broader Today's Market calibration families are not covered"
        ],
    }, indent=2, sort_keys=True) + "\n"


def calibration_partial_message() -> str:
    return "Pricing-role yield calibration is scoped; broader calibration families remain deferred."
