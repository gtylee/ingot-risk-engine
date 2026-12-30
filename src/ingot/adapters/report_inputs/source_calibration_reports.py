"""Explicitly scoped today's-market rate calibration companion reports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily, CalibrationObject,
)
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.report_inputs.source_calibration_build import build_source_calibration_evidence
from ingot.adapters.report_inputs.source_calibration_yield import selected_yield_objects, yield_calibration
from ingot.ore_definitions.curves import CurvesRequest
from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME, render_yield_calibration_report
from ingot.reports.market_calibration_full import (
    MARKET_CALIBRATION_CASHFLOWS_FILENAME, CalibrationCashflow, render_calibration_cashflows,
)

SCOPED_CALIBRATION_FILENAME = "todaysmarketcalibration_rates_scoped.csv"
SCOPED_HELPER_CASHFLOWS_FILENAME = "todaysmarketcalibration_cashflows_rates_scoped.csv"
CALIBRATION_COVERAGE_FILENAME = "todaysmarketcalibration_coverage.json"
_SOURCE_NAMES = ("curveConfigFile", "conventionsFile", "marketDataFile",
                 "marketConfigFile", "fixingDataFile")


@dataclass(frozen=True, slots=True)
class SourceCalibrationReports:
    files: Mapping[str, str]
    coverage: tuple[dict[str, object], ...]
    excluded_families: tuple[str, ...]
    complete: bool
    source_hashes: tuple[tuple[str, str], ...] = ()


def _bound_sources(entrypoint: Path, raw: bytes, *, run_paths: OreRunPaths | None = None):
    root = ET.fromstring(raw)
    if root.tag != "ORE":
        raise ValueError("ORE root is required")
    params = {}
    for node in root.findall("./Setup/Parameter"):
        key = node.get("name", "")
        if not key or key in params:
            raise ValueError("duplicate or missing source Setup parameter")
        params[key] = (node.text or "").strip()
    input_path = (run_paths or OreRunPaths.bind(entrypoint, root)).input_dir
    paths = {}
    for name in _SOURCE_NAMES:
        value = params.get(name)
        if not value:
            if name == "fixingDataFile":
                continue
            raise ValueError(f"missing {name}")
        path = (input_path / value).resolve()
        if not path.is_file():
            raise ValueError(f"source {name} is unavailable")
        paths[name] = path
    return root, date.fromisoformat(params["asofDate"]), paths


def _excluded_families(market_file: Path) -> tuple[str, ...]:
    # Native MarketCalibrationReport populates these aggregate calibration maps
    # if built by the original analytics. Do not claim these reports empty
    # merely because the scoped yield builder did not construct those objects.
    families = {
        "ZeroInflationIndexCurves": "inflationCurve",
        "YYInflationIndexCurves": "inflationCurve",
        "CommodityCurves": "commodityCurve",
        "EquityCurves": "equityDividendCurve",
        "FxVolatilities": "fxVol",
        "SwaptionVolatilities": "irVol",
        "CapFloorVolatilities": "irVol",
        "EquityVolatilities": "eqVol",
        "CommodityVolatilities": "commVol",
        "ZeroInflationCapFloorVolatilities": "cpiVol",
    }
    root = ET.parse(market_file).getroot()
    return tuple(sorted({family for section, family in families.items()
                         if any(len(node) for node in root.findall(section))}))


def _helper_rows(group) -> tuple[CalibrationCashflow, ...]:
    fx_rates = dict(group.fx_rates_to_base)
    rows = []
    for flow in group.cashflows:
        fx = fx_rates[flow.currency]
        pv = flow.amount * flow.discount_factor
        rows.append(CalibrationCashflow(
            group.curve_id, group.pillar_date, group.helper_type, group.quote_key,
            flow.cashflow_no, flow.leg_no, flow.pay_date, flow.flow_type,
            flow.amount, flow.currency, flow.coupon, flow.accrual,
            flow.accrual_start_date, flow.accrual_end_date, flow.accrued_amount,
            flow.fixing_date, flow.fixing_value, flow.notional,
            flow.discount_factor, pv, fx, pv * fx, group.base_currency,
        ))
    return tuple(rows)


def requested_source_calibration_spec(
    raw: bytes, *, include_inactive_curves_analytic: bool = False,
) -> CurvesRequest | None:
    """Determine the native companion request before constructing market files."""
    root = ET.fromstring(raw)
    nodes = root.findall("./Analytics/Analytic[@type='curves']")
    if not nodes:
        return None
    if len(nodes) != 1:
        raise ValueError("exactly one curves analytic is required")
    flag = (nodes[0].findtext("./Parameter[@name='active']") or "").strip().upper()
    if flag == "N" and not include_inactive_curves_analytic:
        return None
    if flag not in {"Y", "N"}:
        raise ValueError("unresolved source curves active flag")
    if flag == "N":
        parameters = {
            node.get("name", ""): (node.text or "").strip()
            for node in nodes[0].findall("./Parameter")
        }
        parameters["active"] = "Y"
        request = CurvesRequest.from_parameters(parameters)
        return request if request.output_todays_market_calibration else None
    request = CurvesRequest.from_ore_xml(raw)
    return request if request.output_todays_market_calibration else None


def build_requested_source_calibration_reports(
    entrypoint: str | Path, *, capture: CalibrationCapture | None = None,
    pricing_configuration: str | None = None,
    required_references: frozenset[str] | None = None,
    include_inactive_curves_analytic: bool = False,
    paths: OreRunPaths | None = None,
) -> SourceCalibrationReports | None:
    """Return a raw-only yield report subset plus explicit per-object coverage.

    Native companion names are reserved for complete requests, not for partial
    extracts. Each helper ledger is backed by a live source-built instrument.
    """
    entrypoint = Path(entrypoint).resolve()
    raw = entrypoint.read_bytes()
    request = requested_source_calibration_spec(
        raw, include_inactive_curves_analytic=include_inactive_curves_analytic)
    if request is None:
        return None
    if (required_references is not None
            and (not isinstance(required_references, frozenset) or not required_references
                 or any(not isinstance(reference, str) or not reference.strip()
                        for reference in required_references))):
        raise ValueError("selected calibration references must be a nonempty immutable set")
    _, asof, paths = _bound_sources(entrypoint, raw, run_paths=paths)
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    configuration = (pricing_configuration or "default").strip()
    if not configuration:
        raise ValueError("selected pricing configuration is empty")
    role = resolve_pricing_configuration(paths["marketConfigFile"], configuration)
    scoped = required_references is not None or configuration != "default"
    selections = selected_yield_objects(role, required_references=required_references)
    if required_references is not None and {
            selection.reference for selection in selections} != set(required_references):
        raise ValueError("selected calibration curve references differ from the source pricing role")
    evidence, blockers = build_source_calibration_evidence(paths, asof, role, selections)
    excluded = _excluded_families(paths["marketConfigFile"])
    calibrations, ledgers, empty_ids, coverage = [], [], [], []
    for selection in selections:
        item = evidence.get(selection.reference)
        if item is None:
            coverage.append(dict(reference=selection.reference, quote_status="UNSUPPORTED",
                                 cashflows_status="UNSUPPORTED",
                                 reason=blockers[selection.reference]))
            continue
        try:
            calibration = yield_calibration(selection, item.curve, item.pillars, asof,
                                            no_helpers=item.helper_free)
        except (ValueError, RuntimeError, ArithmeticError, KeyError) as exc:
            coverage.append(dict(reference=selection.reference, quote_status="UNSUPPORTED",
                                 cashflows_status="UNSUPPORTED", reason=str(exc)))
            continue
        calibrations.append(calibration)
        expected_pillars = {p.quote_key: p.maturity for p in item.pillars}
        expected = set(expected_pillars)
        groups = sorted(item.cashflows, key=lambda g: g.pillar_date)
        actual = {g.quote_key for g in groups}
        if (len(actual) != len(groups) or not actual <= expected
                or any(g.curve_id != selection.curve_id
                       or g.pillar_date != expected_pillars[g.quote_key] for g in groups)):
            raise ValueError("helper ledger identities do not match source quote evidence")
        rows = tuple(row for group in groups for row in _helper_rows(group))
        # Whole-curve coverage for the cashflow report, avoiding a misleading
        # incomplete ledger under one MarketObjectId.
        flows_complete = item.helper_free or actual == expected
        if flows_complete:
            if item.helper_free:
                empty_ids.append(selection.curve_id)
            else:
                ledgers.extend(rows)
        coverage.append(dict(reference=selection.reference, quote_status="COMPUTED",
                             helper_count=len(expected),
                             cashflows_status="COMPUTED" if flows_complete else "PARTIAL",
                             helper_ledger_count=len(actual),
                             cashflow_rows=len(rows) if flows_complete else 0,
                             helper_quote_evidence=([{
                                 "quote_id": pillar.quote_key,
                                 "pillar_date": pillar.maturity.isoformat(),
                                 "market_quote": pillar.quote,
                                 "implied_quote": pillar.implied_quote,
                                 "residual_implied_minus_market": pillar.residual,
                             } for pillar in sorted(item.pillars, key=lambda value: value.maturity)]
                                 if scoped else ()),
                             missing_helper_quote_ids=sorted(expected - actual),
                             cashflow_blocker=item.cashflow_blocker if not flows_complete else ""))
        if capture is not None and flows_complete:
            capture.add(CalibrationEvidence(
                CalibrationObject(CalibrationFamily.NOMINAL, selection.reference), calibration,
                rows, helper_bearing=not item.helper_free))
    # A selected-source report can be complete for its declared curves while
    # remaining narrower than the native whole-market calibration aggregate.
    quote_complete = len(calibrations) == len(selections) and (scoped or not excluded)
    flow_complete = quote_complete and all(row["cashflows_status"] == "COMPUTED"
                                            for row in coverage)
    files = {}
    if calibrations:
        filename = (MARKET_CALIBRATION_FILENAME
                    if quote_complete and capture is None and not scoped
                    else SCOPED_CALIBRATION_FILENAME)
        files[filename] = render_yield_calibration_report(
            tuple(calibrations), required_curve_ids=tuple(c.curve_id for c in calibrations),
            precision=request.todays_market_calibration_precision)
    flow_ids = tuple(sorted({row.market_object_id for row in ledgers} | set(empty_ids)))
    if flow_ids:
        filename = (MARKET_CALIBRATION_CASHFLOWS_FILENAME
                    if flow_complete and capture is None and not scoped
                    else SCOPED_HELPER_CASHFLOWS_FILENAME)
        files[filename] = render_calibration_cashflows(tuple(ledgers),
                                                  required_curve_ids=flow_ids,
                                                  empty_curve_ids=tuple(empty_ids))
    source_hashes = {"oreXml": sha256(raw).hexdigest(), **hashes}
    files[CALIBRATION_COVERAGE_FILENAME] = json.dumps({
        "scope": ("raw-source selected pricing-role yield curves and complete helper ledgers"
                  if scoped else "raw-source default market rates yield curves and complete helper ledgers"),
        "pricing_configuration": configuration,
        "selected_curve_references": [selection.reference for selection in selections],
        "source_sha256": source_hashes,
        "excluded_market_object_families": excluded,
        "quote_report_complete": quote_complete,
        "cashflow_report_complete": flow_complete,
        "curves": coverage,
    }, indent=2, sort_keys=True) + "\n"
    if entrypoint.read_bytes() != raw or any(sha256(paths[k].read_bytes()).hexdigest() != v
                                               for k, v in hashes.items()):
        raise ValueError("source calibration files changed during report construction")
    return SourceCalibrationReports(files, tuple(coverage), excluded, flow_complete,
                                    tuple(sorted(source_hashes.items())))
