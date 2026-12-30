"""Request-owned calibration companions for the ordinary CLI publisher."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.source_calibration_stage import (
    CalibrationReportStage, stage_pricing_scope_calibration_reports,
)
from ingot.adapters.report_inputs.source_calibration_reports import CALIBRATION_COVERAGE_FILENAME
from ingot.adapters.ore_cli_output_path import report_output_directory
from ingot.engine import EngineCapabilityStatus
from ingot.reports.publication import publish_report_files
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_request import OreReportRequest

SCOPED_CALIBRATION_FILENAME = "todaysmarketcalibration_rates_scoped.csv"
SCOPED_HELPER_CASHFLOWS_FILENAME = "todaysmarketcalibration_cashflows_rates_scoped.csv"


@dataclass(frozen=True, slots=True)
class CliPublicationPlan:
    """Complete, validated destination set for one ordinary CLI run."""

    output_dir: Path
    log_path: Path
    report_paths: tuple[Path, ...]
    report_names: tuple[str, ...]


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


def minimal_setup_report_names(request) -> tuple[str, ...]:
    """Inventory every file the ordinary MinimalSetup writer will publish."""
    request.validate_source_files()
    analytics = request.analytics
    deterministic = ("npv", "cashflow", "curves")
    if not set(deterministic).issubset(analytics):
        raise ValueError("cannot plan incomplete MinimalSetup deterministic reports")
    names = [analytics[kind].get("outputFileName", "") for kind in deterministic]
    if any(not name for name in names):
        raise ValueError("cannot plan MinimalSetup reports without configured output names")
    if request.output_todays_market_calibration:
        names.extend(("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"))
    if request.simulation_active:
        portfolio = ET.parse(request.files["portfolio_swap.xml"]).getroot()
        trades = portfolio.findall("./Trade")
        if len(trades) != 1 or not trades[0].get("id"):
            raise ValueError("cannot safely plan MinimalSetup trade exposure output")
        trade_id = trades[0].get("id", "")
        if Path(trade_id).name != trade_id or trade_id in {".", ".."}:
            raise ValueError("cannot safely plan MinimalSetup trade exposure output")
        simulation = analytics.get("simulation", {})
        xva = analytics.get("xva", {})
        names.extend((simulation.get("cubeFile", ""),
                      simulation.get("aggregationScenarioDataFileName", ""),
                      xva.get("rawCubeOutputFile", ""), xva.get("netCubeOutputFile", ""),
                      "exposure_nettingset_CPTY_A.csv", f"exposure_trade_{trade_id}.csv",
                      "xva.csv", "ingot_compatibility_xva.json",
                      "ingot_compatibility_cube.csv", "ingot_compatibility_exposure.csv"))
    else:
        names.append("ingot_minimal_setup_manifest.json")
    return tuple(names)


def ordinary_report_names(root: ET.Element) -> tuple[str, ...]:
    """Inventory files emitted by the generic report writer, or fail closed."""
    analytics_blocks = root.findall("./Analytics")
    if len(analytics_blocks) != 1:
        raise ValueError("cannot safely plan ordinary outputs without one Analytics block")
    names: list[str] = []
    seen_kinds: set[str] = set()
    analytics = analytics_blocks[0]
    if any(child.tag != "Analytic" for child in analytics):
        raise ValueError("cannot safely plan unrecognized Analytics output configuration")
    for analytic in analytics.findall("./Analytic"):
        params = parameter_values(analytic, f"analytic {analytic.get('type')!r}")
        active = params.get("active", "N").upper()
        if active not in {"Y", "N"}:
            raise ValueError(f"analytic {analytic.get('type')!r} active must be Y or N")
        if active != "Y":
            continue
        kind = (analytic.get("type") or "").strip()
        if kind not in {"npv", "cashflow"}:
            raise ValueError(f"cannot safely plan active analytic {kind!r}")
        if kind in seen_kinds:
            raise ValueError(f"cannot safely plan duplicate active analytic {kind!r}")
        seen_kinds.add(kind)
        allowed = {"active", "outputFileName"} | ({"baseCurrency"} if kind == "npv" else set())
        if set(params) - allowed:
            raise ValueError(f"cannot safely plan unrepresented active {kind} parameters")
        filename = params.get("outputFileName", "")
        if not filename:
            raise ValueError(f"cannot determine outputFileName for active {kind} analytic")
        names.append(filename)
    if not names:
        raise ValueError("cannot plan ordinary outputs without an active report")
    return tuple(names)


def plan_ordinary_publication(ore_xml: Path, dispatch, *,
                              extra_report_names: tuple[str, ...] = ()) -> CliPublicationPlan:
    """Resolve and validate ordinary report destinations before publication."""
    ore_xml = Path(ore_xml).resolve()
    root = ET.parse(ore_xml).getroot()
    setups = root.findall("./Setup")
    if len(setups) != 1:
        raise ValueError("cannot safely plan ordinary outputs without one Setup block")
    logging_blocks = root.findall("./Logging")
    if len(logging_blocks) > 1:
        raise ValueError("cannot safely plan ordinary outputs with multiple Logging blocks")
    setup = parameter_values(setups[0], "Setup")
    logging = parameter_values(logging_blocks[0], "Logging") if logging_blocks else {}
    output_dir = report_output_directory(ore_xml)
    request = dispatch.request
    if request is not None and output_dir != request.output_root:
        raise ValueError("CLI output plan differs from the resolved MinimalSetup outputPath")
    if dispatch.capability == "original_cli_reports":
        report_names = dispatch.prepared_result.publication_names
    elif dispatch.capability == "curvebuilding_discount_ratio":
        from ingot.adapters.curvebuilding_discountratio_cli import available_report_contents
        if dispatch.prepared_result is None:
            raise ValueError("DiscountRatio dispatch did not prepare a source-bound result")
        report_names = tuple(filename for filename, _ in
                             available_report_contents(dispatch.prepared_result)) + (
                                 "ingot_original_report_manifest.json",)
    elif request is not None:
        report_names = minimal_setup_report_names(request)
    else:
        report_names = ordinary_report_names(root)
    report_names = (*report_names, *extra_report_names)
    log_name = logging.get("logFile") or setup.get("logFile") or "log.txt"
    name = Path(log_name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"logFile must stay within outputPath: {log_name!r}")
    log_candidate = output_dir / name
    if log_candidate.is_symlink():
        raise ValueError(f"logFile must not be a symlink: {log_candidate}")
    log_target = log_candidate.resolve()
    if not log_target.is_relative_to(output_dir):
        raise ValueError("logFile must stay within outputPath after resolving symlinks")
    if log_target.exists() and not log_target.is_file():
        raise ValueError(f"logFile must name a file: {log_target}")
    report_targets = []
    for filename in report_names:
        report_name = Path(filename)
        if not filename or report_name.is_absolute() or ".." in report_name.parts or report_name.name != filename:
            raise ValueError(f"report destination must be a plain filename: {filename!r}")
        report_target = (output_dir / report_name).resolve()
        if not report_target.is_relative_to(output_dir):
            raise ValueError(f"report destination escapes outputPath: {filename!r}")
        report_targets.append(report_target)
    targets = [*report_targets, log_target]
    if len({target.as_posix().casefold() for target in targets}) != len(targets):
        raise ValueError("planned output files collide")
    return CliPublicationPlan(output_dir, log_target, tuple(report_targets), report_names)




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
