"""Bound original ORE observation-exercise reports to the ordinary CLI.

Conditional observation pricing is a distinct analytic from today's-market
NPV and contractual cashflow reports. The scoped filenames and coverage
manifest deliberately make this distinction visible until the original
requested report bundle is fully represented.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_observation_exercise_reports import (
    render_observation_exercise_scoped_reports,
)
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.scenario_inputs.exposure_observation_exercise import (
    build_observation_exercise_exposure,
)
from ingot.reports.publication import report_filename


_COVERAGE = "observation_exercise_coverage.json"
_SCOPED_SUFFIX = "_observation_scoped.csv"


def _safe(name: str | None, default: str | None = None) -> str | None:
    value = name if name is not None else default
    if value is not None and not report_filename(value):
        raise ValueError(f"unsafe configured observation report filename {value!r}")
    return value


def _scoped_filename(name: str) -> str:
    """Preserve the configured CSV stem without occupying the full output."""
    path = Path(name)
    return path.stem + "_observation_scoped" + path.suffix


def _flag(analytic, name, default):
    value = analytic.parameter(name, default)
    if value not in {"Y", "N"}:
        raise ValueError(f"unresolved source {analytic.name}/{name} flag")
    return value == "Y"


def _artifact(name, analytic, status, files=(), *, blockers=(), unavailable=(), **details):
    return {
        "name": name, "analytic": analytic, "requested": True, "status": status,
        "output_files": tuple(files), "row_count": None, "blockers": tuple(blockers),
        "unavailable_native_outputs": tuple(unavailable), **details,
    }


def build_observation_exercise_cli_artifacts(source: Path):
    """Compute source observations and publish only represented report rows."""
    source = Path(source).resolve()
    raw = source.read_bytes()
    active = read_ore_report_request(ET.fromstring(raw)).active_by_name
    if not {"npv", "simulation", "xva"} <= set(active):
        raise ValueError("observation exercise CLI requires NPV, simulation and XVA source analytics")
    sim, xva = active["simulation"], active["xva"]
    cube = _safe(sim.parameter("cubeFile"), "cube.csv.gz")
    scenario = _safe(sim.parameter("aggregationScenarioDataFileName"), "scenariodata.csv.gz")
    if (xva.parameter("cubeFile") != cube or xva.parameter("scenarioFile") != scenario):
        raise ValueError("configured simulation and XVA artifact identity differs")
    raw_name = _safe(xva.parameter("rawCubeOutputFile"))
    net_name = _safe(xva.parameter("netCubeOutputFile"))
    individual = _flag(xva, "writeIndividualExposureReports", "Y")
    net_exposure = _flag(xva, "exposureProfiles", "N")
    trade_exposure = _flag(xva, "exposureProfilesByTrade", "N")
    _flag(active["npv"], "additionalResults", "N")
    # Report destinations are validated before computation, including unavailable
    # native destinations: an invalid source request must not be partially run.
    npv_name = _safe(active["npv"].output_file("npv.csv"))
    cashflow_name = (_safe(active["cashflow"].output_file("flows.csv"))
                     if "cashflow" in active else None)
    curves_name = (_safe(active["curves"].output_file("curves.csv"))
                   if "curves" in active else None)
    calibration_name = (_safe(active["calibration"].parameter("outputFile"), "calibration.csv")
                        if "calibration" in active else None)
    configured = [name for name in (
        cube, scenario, raw_name, net_name, npv_name, cashflow_name, curves_name,
        calibration_name, "xva.csv") if name is not None]
    if len({name.casefold() for name in configured}) != len(configured):
        raise ValueError("configured observation report filenames collide")

    run = build_observation_exercise_exposure(source)
    if (source.read_bytes() != raw
            or run.source_sha256.get("oreXml") != sha256(raw).hexdigest()):
        raise ValueError("observation report source entrypoint changed during valuation")
    scoped = render_observation_exercise_scoped_reports(run)
    reports = {}

    def publish(name, content):
        if not report_filename(name) or name.casefold() in {key.casefold() for key in reports}:
            raise ValueError(f"invalid or colliding scoped report filename {name!r}")
        if name.casefold() in {key.casefold() for key in configured}:
            raise ValueError(f"scoped filename occupies configured native destination {name!r}")
        reports[name] = content

    for filename, value in scoped.items():
        if filename == "rawcube" + _SCOPED_SUFFIX:
            if raw_name is not None:
                publish(_scoped_filename(raw_name), value)
        elif filename == "netcube" + _SCOPED_SUFFIX:
            if net_name is not None and run.complete_netting_sets:
                publish(_scoped_filename(net_name), value)
        elif filename.startswith("exposure_trade_"):
            if individual and trade_exposure:
                publish(filename, value)
        elif filename.startswith("exposure_nettingset_"):
            if individual and net_exposure:
                publish(filename, value)
        else:
            publish(filename, value)

    excluded = dict(run.excluded)
    complete_nets = tuple(sorted(run.complete_netting_sets))
    incomplete_nets = tuple(sorted(set(run.source_netting_sets) - set(complete_nets)))
    blockers = [
        "Scoped conditional observation marks and unilateral CVA are published; "
        "native whole-portfolio report names are reserved for complete supported coverage."
    ]
    if excluded:
        blockers.append("Unsupported source trade(s): " + "; ".join(
            f"{key}: {reason}" for key, reason in sorted(excluded.items())))
    if incomplete_nets:
        blockers.append("Incomplete netting sets omitted: " + ", ".join(incomplete_nets))
    if not individual and (trade_exposure or net_exposure):
        blockers.append("Combined exposure report format is not represented by this route")
    blockers.append("CVA sensitivity and collateral side reports not yet published by this route")

    xva_unavailable = tuple(name for name in (raw_name, net_name, "xva.csv") if name is not None)
    if individual and trade_exposure:
        xva_unavailable += tuple(
            f"exposure_trade_{tid}.csv" for tid in sorted((*run.assignments.trade_ids, *excluded)))
    if individual and net_exposure:
        xva_unavailable += tuple(f"exposure_nettingset_{net}.csv" for net in run.source_netting_sets)
    artifacts = [
        _artifact("observation_exercise", "xva", "PARTIAL", tuple(reports),
            blockers=blockers, unavailable=xva_unavailable,
            coverage_file=_COVERAGE, source_sha256=dict(run.source_sha256),
            included_trades=tuple(sorted(run.assignments.trade_ids)), excluded_trades=excluded,
            complete_netting_sets=complete_nets, omitted_incomplete_netting_sets=incomplete_nets,
            path_count=len(run.numeraires.path_ids), observation_count=len(run.dates),
            computed_adjustments=("CVA",), strict_parity_claim=False),
        _artifact("simulation", "simulation", "UNSUPPORTED",
            unavailable=(cube, scenario), coverage_file=_COVERAGE,
            blockers=("Source-configured paths were used for supported trades, but the "
                      "configured native simulation cube and aggregation scenario transport "
                      "are not published by this scoped route.",)),
        _artifact("npv", "npv", "UNSUPPORTED", unavailable=(npv_name,),
            blockers=("The observation t0 marks belong to the sampled simulation market, "
                      "not a complete deterministic pricing-market NPV report.",)),
    ]
    if _flag(active["npv"], "additionalResults", "N"):
        artifacts.append(_artifact("additional_results", "npv", "UNSUPPORTED",
            unavailable=("additional_results.csv",),
            blockers=("Full source portfolio deterministic engine additional results are not published.",)))
    for analytic, name, blocker in (
        ("cashflow", cashflow_name, "Contractual payment ledger and deterministic flows are not published."),
        ("curves", curves_name, "Complete requested market curves report is not published by this route."),
        ("calibration", calibration_name, "Whole-model calibration report schema is not published by this route."),
    ):
        if analytic in active:
            artifacts.append(_artifact(analytic, analytic, "UNSUPPORTED",
                unavailable=(name,), blockers=(blocker,)))
    represented = {"npv", "simulation", "xva", "cashflow", "curves", "calibration"}
    for analytic in active:
        if analytic not in represented:
            artifacts.append(_artifact(analytic, analytic, "UNSUPPORTED",
                blockers=("Requested analytic is outside this observation exercise report route.",)))
    return reports, tuple(artifacts), tuple(active)
