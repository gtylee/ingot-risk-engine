#!/usr/bin/env python3
"""Run a bounded, raw-only ORE Examples matrix through INGOT and optional PythonORE lanes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ORE_ROOT = "/Users/gordonlee/Documents/Engine"
DEFAULT_INGOT_PYTHON = "/private/tmp/pythonore-venv/bin/python"
REFERENCE_LANES = {
    "historical": {
        "commit": "e2dff507ce68d30a8f23aa067f4a7112270bf635",
        "root": "/private/tmp/pythonore-e2dff507c",
    },
    "current": {
        "commit": "79525e96ba022b4a15893132bcf72ef634cf1c9d",
        "root": "/private/tmp/pythonore-79525e96",
    },
}
DEFAULT_MATRIX = (
    "Examples/Legacy/Example_51/Input/ore.xml",
    "Examples/CurveBuilding/Input/ore_discountratio_eur.xml",
    "Examples/MinimalSetup/Input/ore.xml",
    "Examples/Exposure/Input/ore_fx.xml",
    "Examples/Exposure/Input/ore_fra.xml",
    "Examples/Exposure/Input/ore_capfloor.xml",
    "Examples/Exposure/Input/ore_ccs.xml",
    "Examples/Exposure/Input/ore_swaption.xml",
    "Examples/ExposureWithCollateral/Input/ore_mpor.xml",
    "Examples/CurveBuilding/Input/ore_consistency_ois.xml",
    "Examples/MarketRisk/Input/ore_sensi.xml",
)
FORBIDDEN_INPUT_COMPONENTS = {"output", "expectedoutput", "reference", "references",
                              "cache", ".cache", "generated", "results"}
OPTIONAL_NUMERIC_ABSENCE = {
    "npv": {"NPV(Base)", "Notional(Base)"},
    "cashflow": {"fixingValue", "FXRate(Local-Base)", "PresentValue(Base)",
                 "FloorStrike", "CapStrike", "FloorVolatility", "CapVolatility",
                 "EffectiveFloorVolatility", "EffectiveCapVolatility"},
}
FX_FORWARD_SETTLEMENT_NUMERIC_ABSENCE = frozenset({
    "Coupon", "Accrual", "AccruedAmount", "Notional",
})
FX_FORWARD_SETTLEMENT_DATE_ABSENCE = frozenset({
    "AccrualStartDate", "AccrualEndDate",
})
DATE_FIELDS = {"npv": {"Maturity"},
               "cashflow": {"PayDate", "AccrualStartDate", "AccrualEndDate", "fixingDate"},
               "curves": {"Date"},
               "rawcube": {"Date"}, "netcube": {"Date"},
               "exposure_nettingset": {"Date"}, "exposure_trade": {"Date"},
               "xva": set(),
               "market_calibration_cashflows": {
                   "PillarDate", "PayDate", "AccrualStartDate", "AccrualEndDate", "fixingDate"}}
OPTIONAL_DATE_ABSENCE = {"cashflow": {"fixingDate"}}
OPTIONAL_EMPTY_TEXT = {"npv": {"NettingSet", "CounterParty"}}
OPTIONAL_TEXT_ABSENCE = {"npv": {"NpvCurrency", "NotionalCurrency"}}
MINIMAL_SETUP_PARTIAL_NPV_COLUMNS = (
    "#TradeId", "TradeType", "Maturity", "MaturityTime", "NPV", "NpvCurrency",
    "NPV(Base)", "BaseCurrency", "Notional", "NotionalCurrency", "Notional(Base)",
    "NettingSet", "CounterParty",
)
MINIMAL_SETUP_PARTIAL_FLOW_COLUMNS = (
    "#TradeId", "Type", "CashflowNo", "LegNo", "PayDate", "FlowType", "Amount",
    "Currency", "Coupon", "Accrual", "AccrualStartDate", "AccrualEndDate",
    "AccruedAmount", "fixingDate", "fixingValue", "Notional", "DiscountFactor",
    "PresentValue", "FXRate(Local-Base)", "PresentValue(Base)", "BaseCurrency",
    "FloorStrike", "CapStrike", "FloorVolatility", "CapVolatility",
    "EffectiveFloorVolatility", "EffectiveCapVolatility",
)
MINIMAL_SETUP_PARTIAL_CURVE_COLUMNS = (
    "#Tenor", "Date", "EUR", "GBP", "BANK_EUR_BORROW", "BANK_EUR_LEND",
    "EUR-EONIA", "EUR-EURIBOR-6M", "GBP-LIBOR-3M", "GBP-LIBOR-6M",
    "GBP-SONIA", "BANK", "CPTY_A", "CPTY_B",
)
MINIMAL_SETUP_PARTIAL_CALIBRATION_COLUMNS = (
    "#MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1", "ResultKey2",
    "ResultKey3", "ResultType", "ResultValue",
)
MINIMAL_SETUP_PARTIAL_CALIBRATION_CASHFLOW_COLUMNS = (
    "#MarketObjectType", "MarketObjectId", "PillarDate", "RateHelperType", "MdLabel",
    "CashflowNo", "LegNo", "PayDate", "FlowType", "Amount", "Currency", "Coupon",
    "Accrual", "AccrualStartDate", "AccrualEndDate", "AccruedAmount", "fixingDate",
    "fixingValue", "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
    "PresentValue(Base)", "BaseCurrency",
)
MINIMAL_SETUP_PARTIAL_CUBE_COLUMNS = (
    "TradeId", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value", "ValueUnit",
)
MINIMAL_SETUP_PARTIAL_EXPOSURE_COLUMNS = (
    "Date", "ProcessTime", "EPE", "ENE", "PFE", "ValueUnit",
)
MINIMAL_SETUP_PARTIAL_RAW_INPUTS = frozenset({
    "ore.xml", "simulation.xml", "curveconfig.xml", "conventions.xml",
    "todaysmarket.xml", "market_20160205_flat.txt", "fixings_20160205.txt",
    "netting.xml", "portfolio_swap.xml", "pricingengine.xml",
})
MINIMAL_SETUP_PARTIAL_VALIDATION_SCOPE = (
    "Declared schemas, row counts, unique keys, finite values, basic ranges, and selected "
    "internal consistency checks, including rounded ORE cube/report rows against the "
    "higher-precision diagnostic cube; source pricing and XVA are not independently repriced."
)
MINIMAL_SETUP_ENTRYPOINT = "Examples/MinimalSetup/Input/ore.xml"
MINIMAL_SETUP_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"

sys.path.insert(0, str(REPO / "scripts"))
import ore_example_inventory as inventory  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
from ingot.adapters.ore_input import read_request  # noqa: E402
from ingot.errors import UnsupportedInputError  # noqa: E402
from ingot.adapters.ore_swap_request import (requires_fixing_aware_swap_contract,
                                             read_configured_eur_swap_request)  # noqa: E402
from ingot.validation.fast import REPORT_SCHEMAS  # noqa: E402
from ingot.validation.fast.contracts import (  # noqa: E402
    NumericField,
    ReportSchema,
    REPORT_ARTIFACT_CONTRACTS,
)
from ingot.validation.fast.ore_simulation_artifacts import inspect_ore_simulation_artifact  # noqa: E402
from ingot.ore_definitions.simulation_artifacts import (  # noqa: E402
    read_ore_aggregation_scenario_data,
    read_ore_npv_cube,
)
from ingot.validation.compare import ComparisonError, compare_csv  # noqa: E402
from native_ore_reference import run_native_ore_reference  # noqa: E402


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _source_provenance() -> dict[str, Any]:
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=REPO
    ).decode("utf-8", errors="surrogateescape").split("\0")
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=REPO
    ).decode("utf-8", errors="surrogateescape").split("\0")
    paths = sorted({path for path in tracked + untracked
                    if path and Path(path).suffix == ".py" and (REPO / path).is_file()})
    file_hashes = {path: sha256_bytes((REPO / path).read_bytes()) for path in paths}
    payload = "".join(f"{path}\0{file_hashes[path]}\n" for path in paths).encode("utf-8")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                           cwd=REPO, capture_output=True, text=True, check=True).stdout
    return {
        "ingot_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "worktree_dirty": bool(dirty),
        "effective_python_source_sha256": sha256_bytes(payload),
        "source_hash_scope": "all tracked and untracked nonignored Python files; includes runner, adapters, comparators and report schemas",
        "source_file_count": len(paths),
        "source_file_sha256": file_hashes,
    }


def _report_contract_manifest(cases: list[dict[str, Any]]) -> dict[str, Any]:
    schema_names = {analytic["type"] for case in cases
                    for analytic in case.get("active_analytics", [])}
    for case in cases:
        schema_names.update(spec.get("schema_name", spec["analytic"])
                            for spec in _report_specs(case.get("active_analytics", [])))
        if case.get("entrypoint") == "Examples/MinimalSetup/Input/ore.xml":
            schema_names.update({"rawcube", "netcube", "exposure_nettingset",
                                 "exposure_trade", "xva"})
    result = {}
    for schema_name in sorted(schema_names):
        schema = REPORT_SCHEMAS.get(schema_name)
        if schema:
            result[schema_name] = {**schema.to_dict(), "status": "DECLARED"}
        elif schema_name in REPORT_ARTIFACT_CONTRACTS:
            result[schema_name] = dict(REPORT_ARTIFACT_CONTRACTS[schema_name])
        else:
            result[schema_name] = {"status": "UNDECLARED"}
    return result


def _is_forbidden_source_path(path: str) -> bool:
    return any(part.casefold() in FORBIDDEN_INPUT_COMPONENTS for part in PurePosixPath(path).parts)


def stage_case(source: inventory.GitSource, case: dict[str, Any], target: Path,
               *, derived_pricing_only: bool = False) -> dict[str, Any]:
    """Copy only the pinned raw dependency closure under its original Examples paths."""
    examples_root = target / "Examples"
    examples_root.mkdir(parents=True, exist_ok=True)
    dependencies = case.get("raw_dependency_closure", [])
    if not dependencies or not case.get("dependency_closed"):
        raise ValueError("raw dependency closure is incomplete")
    file_hashes: dict[str, str] = {}
    for item in dependencies:
        path = item["path"]
        if not path.startswith("Examples/") or _is_forbidden_source_path(path):
            raise ValueError(f"refusing non-raw or out-of-root dependency: {path}")
        raw = source.read(path)
        actual = sha256_bytes(raw)
        if actual != item["sha256"]:
            raise ValueError(f"pinned input hash changed while staging: {path}")
        destination = examples_root / PurePosixPath(path).relative_to("Examples")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        file_hashes[path] = actual
    entry_rel = PurePosixPath(case["entrypoint"]).relative_to(case["case_root"])
    staged_entry = examples_root / PurePosixPath(case["case_root"]).relative_to("Examples") / entry_rel
    original_bytes = staged_entry.read_bytes()
    result: dict[str, Any] = {"entrypoint": case["entrypoint"], "staged_entrypoint": str(staged_entry),
                              "source_xml_sha256": case["source_xml_sha256"],
                              "staged_raw_file_count": len(file_hashes),
                              "staged_input_sha256": file_hashes,
                              "derived_pricing_only": False}
    if derived_pricing_only:
        root = ET.fromstring(original_bytes)
        disabled: list[str] = []
        portfolio_types = {item.casefold() for item in case.get("portfolio", {}).get("trade_types", [])}
        retained_types = {"npv", "cashflow"}
        cashflow_reason = None
        if "fxforward" in portfolio_types:
            retained_types.discard("cashflow")
            cashflow_reason = "cashflow analytic is unsupported for portfolios containing FX forwards"
        for analytic in root.findall("./Analytics/Analytic"):
            params = {node.get("name", ""): (node.text or "").strip()
                      for node in analytic.findall("./Parameter")}
            if params.get("active", "N").upper() != "Y":
                continue
            kind = analytic.get("type", "").strip().lower()
            if kind not in retained_types:
                node = analytic.find("./Parameter[@name='active']")
                if node is None:
                    node = ET.SubElement(analytic, "Parameter", {"name": "active"})
                node.text = "N"
                disabled.append(kind)
        if not any(
            analytic.get("type", "").lower() == "npv"
            and analytic.findtext("./Parameter[@name='active']", "N").strip().upper() == "Y"
            for analytic in root.findall("./Analytics/Analytic")
        ):
            raise ValueError("pricing-only derivation requires an original active NPV analytic")
        adapted = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        staged_entry.write_bytes(adapted)
        result.update({"derived_pricing_only": True,
                       "derivation": "copy of raw entrypoint retaining only analytics supported by the current pricing adapter",
                       "retained_analytics": sorted(retained_types),
                       "disabled_analytics": disabled,
                       "disabled_analytic_reason": cashflow_reason,
                       "source_xml_sha256": case["source_xml_sha256"],
                       "effective_xml_sha256": sha256_bytes(adapted)})
    else:
        result["effective_xml_sha256"] = sha256_bytes(original_bytes)
    return result


def _analytics_from_file(path: Path) -> list[dict[str, Any]]:
    root = ET.parse(path).getroot()
    active: list[dict[str, Any]] = []
    analytics = root.find("./Analytics")
    if analytics is None:
        return active
    for node in analytics.findall("./Analytic"):
        params = {p.get("name", ""): (p.text or "").strip()
                  for p in node.findall("./Parameter")}
        if params.get("active", "N").upper() == "Y":
            active.append({"type": node.get("type", "").strip().lower(), "parameters": params})
    return active


def _output_directory(entrypoint: Path, case_root: Path, staging_root: Path) -> Path:
    root = ET.parse(entrypoint).getroot()
    setup = {n.get("name"): (n.text or "").strip()
             for n in root.findall("./Setup/Parameter")}
    value = setup.get("outputPath", "Output")
    configured = Path(value)
    if configured.is_absolute():
        raise ValueError(f"absolute outputPath is blocked: {value}")
    result = _path_inside_staging(case_root, value, staging_root, "outputPath")
    raw_input = _validated_input_directory(entrypoint, case_root, staging_root)
    if result == raw_input or result.is_relative_to(raw_input) or raw_input.is_relative_to(result):
        raise ValueError("configured outputPath overlaps raw inputPath")
    return result


def _path_inside_staging(base: Path, value: str, staging_root: Path, label: str) -> Path:
    configured = Path(value)
    if configured.is_absolute():
        raise ValueError(f"absolute {label} is blocked: {value}")
    root = staging_root.resolve()
    candidate = Path(os.path.abspath(base.resolve() / configured))
    if not candidate.is_relative_to(root):
        raise ValueError(f"{label} escapes staging root: {value}")
    cursor = root
    for part in candidate.relative_to(root).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"symlink {label} is blocked: {value}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} resolves outside staging root: {value}")
    return resolved


def _validated_input_directory(entrypoint: Path, case_root: Path,
                               staging_root: Path) -> Path:
    """Validate inputPath and every consumed file using INGOT's path semantics."""
    root = ET.parse(entrypoint).getroot()
    setup = {n.get("name"): (n.text or "").strip()
             for n in root.findall("./Setup/Parameter")}
    input_value = setup.get("inputPath", "Input")
    input_root = _path_inside_staging(case_root, input_value, staging_root, "inputPath")
    if not input_root.is_dir():
        raise ValueError(f"inputPath is not a staged directory: {input_value}")
    for name, value in setup.items():
        if not inventory._is_file_parameter(name, value) or inventory._is_output_parameter(name, value):
            continue
        path = _path_inside_staging(input_root, value, staging_root, f"Setup.{name}")
        if not path.is_file():
            raise ValueError(f"Setup.{name} is not a staged file: {value}")
    analytics = _analytics_from_file(entrypoint)
    for analytic in analytics:
        for name, value in analytic["parameters"].items():
            if not inventory._is_file_parameter(name, value) or inventory._is_output_parameter(name, value):
                continue
            if name.lower() in inventory.RUNTIME_INTERMEDIATE_PARAMETERS:
                continue
            path = _path_inside_staging(input_root, value, staging_root,
                                        f"Analytics.{analytic['type']}.{name}")
            if not path.is_file():
                raise ValueError(f"Analytics.{analytic['type']}.{name} is not a staged file: {value}")
    return input_root


def _source_selected_curves_schema(
    entrypoint: Path, case_root: Path, staging_root: Path,
) -> ReportSchema:
    """Build the curves report contract from this request's selected market roles."""
    root = ET.parse(entrypoint).getroot()
    setup_blocks = root.findall("./Setup")
    if root.tag != "ORE" or len(setup_blocks) != 1:
        raise ValueError("curves report needs one ORE Setup block")
    curves_analytics = root.findall("./Analytics/Analytic[@type='curves']")
    active_curves = [node for node in curves_analytics
                     if any((parameter.text or "").strip().upper() == "Y"
                            for parameter in node.findall("./Parameter[@name='active']"))]
    if len(active_curves) != 1:
        raise ValueError("curves report needs one unambiguous active curves analytic")
    configuration_nodes = active_curves[0].findall("./Parameter[@name='configuration']")
    if len(configuration_nodes) > 1:
        raise ValueError("curves analytic configuration is ambiguous")
    configuration = ((configuration_nodes[0].text or "").strip()
                      if configuration_nodes else "default")
    if not configuration:
        raise ValueError("curves analytic configuration cannot be empty")
    setup = setup_blocks[0]
    market_nodes = setup.findall("./Parameter[@name='marketConfigFile']")
    if len(market_nodes) != 1 or not (market_nodes[0].text or "").strip():
        raise ValueError("Setup.marketConfigFile is missing or ambiguous")
    input_root = _validated_input_directory(entrypoint, case_root, staging_root)
    market_path = _path_inside_staging(
        input_root, (market_nodes[0].text or "").strip(), staging_root,
        "Setup.marketConfigFile",
    )
    from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
        _selected_columns,
    )

    _, selected = _selected_columns(market_path, market_path.read_bytes(), configuration)
    names = tuple(name for _, name, _ in selected)
    if not names or len(set(names)) != len(names):
        raise ValueError("selected market roles do not define unique curves report columns")
    base = REPORT_SCHEMAS["curves"]
    if set(names) & {"#Tenor", "Date"}:
        raise ValueError("selected market role collides with a curves report key column")
    return ReportSchema(
        name=base.name,
        version=base.version,
        columns=("#Tenor", "Date", *names),
        keys=base.keys,
        numeric={name: NumericField("dimensionless", 1e-12) for name in names},
        allow_empty=base.allow_empty,
        allow_empty_key_fields=base.allow_empty_key_fields,
    )


def _market_calibration_output_option(
    active_analytics: list[dict[str, Any]],
) -> bool | None:
    """Resolve ORE's curves-analytic output flag; absent means ORE's true default."""
    curves = next((item for item in active_analytics if item.get("type") == "curves"), None)
    if curves is None:
        return False
    parameters = curves.get("parameters", {})
    value = str(parameters.get("outputTodaysMarketCalibration", "Y")).strip().upper()
    if value in {"Y", "YES", "TRUE", "1"}:
        return True
    if value in {"N", "NO", "FALSE", "0"}:
        return False
    return None


def _report_specs(active_analytics: list[dict[str, Any]]) -> list[dict[str, str]]:
    specs = []
    for analytic in active_analytics:
        for name, value in sorted(analytic["parameters"].items()):
            if inventory._is_report_file_parameter(name, value):
                spec = {"analytic": analytic["type"], "parameter": name, "file": value}
                schema_by_parameter = {
                    "rawcubeoutputfile": "rawcube", "netcubeoutputfile": "netcube",
                }
                schema_name = schema_by_parameter.get(name.casefold())
                if schema_name:
                    spec["schema_name"] = schema_name
                specs.append(spec)
        if analytic["type"] == "simulation":
            artifact_contracts = {
                "cubeFile": ("ore_npv_cube", "ore_npv_cube"),
                "aggregationScenarioDataFileName": (
                    "ore_aggregation_scenario_data", "ore_aggregation_scenario_data"),
            }
            for name, (schema_name, artifact_format) in artifact_contracts.items():
                value = analytic["parameters"].get(name)
                if value:
                    specs.append({"analytic": "simulation", "parameter": name,
                                  "file": value, "artifact_only": True,
                                  "schema_name": schema_name,
                                  "artifact_format": artifact_format})
        if analytic["type"] == "xva" and not any(
                spec.get("analytic") == "xva" and spec.get("file") == "xva.csv"
                for spec in specs):
            specs.append({"analytic": "xva", "parameter": "defaultOutput",
                          "file": "xva.csv", "schema_name": "xva"})
        if analytic["type"] == "curves":
            parameters = analytic["parameters"]
            if "outputFileName" not in parameters:
                specs.append({"analytic": "curves", "parameter": "outputFileName",
                              "file": "curves.csv"})
            elif not parameters["outputFileName"].strip():
                specs.append({
                    "analytic": "curves", "parameter": "outputFileName",
                    "file": "curves.csv",
                    "configuration_error": "curves outputFileName cannot be empty",
                })
            elif not any(spec.get("analytic") == "curves"
                         and spec.get("parameter") == "outputFileName" for spec in specs):
                specs.append({"analytic": "curves", "parameter": "outputFileName",
                              "file": parameters["outputFileName"]})
            calibration_output = _market_calibration_output_option([analytic])
            if calibration_output is True:
                specs.extend((
                    {"analytic": "curves", "parameter": "outputTodaysMarketCalibration",
                     "file": "todaysmarketcalibration.csv", "schema_name": "market_calibration"},
                    {"analytic": "curves", "parameter": "outputTodaysMarketCalibration",
                     "file": "todaysmarketcalibration_cashflows.csv",
                     "schema_name": "market_calibration_cashflows"},
                ))
            elif calibration_output is None:
                specs.append({
                    "analytic": "curves", "parameter": "outputTodaysMarketCalibration",
                    "file": "todaysmarketcalibration.csv",
                    "configuration_error": (
                        "curves outputTodaysMarketCalibration is not a native ORE boolean"),
                })
    return specs


def _validate_report_rows(analytic: str, schema: Any,
                          rows: list[dict[str, str]]) -> list[str]:
    errors: list[str] = []
    for number, row in enumerate(rows, 2):
        if None in row or set(row) != set(schema.columns):
            errors.append(f"row {number}: CSV width differs from header")
            continue
        for column in schema.columns:
            value = row[column]
            if value is None:
                errors.append(f"row {number}: missing {column}")
                continue
            value = value.strip()
            fx_forward_settlement = (
                analytic == "cashflow"
                and row.get("Type", "").strip() == "FxForward"
                and row.get("FlowType", "").strip() == "Notional"
            )
            if schema.typed_value and column == schema.typed_value[1]:
                type_name = row.get(schema.typed_value[0], "").strip()
                if type_name == "double":
                    try:
                        numeric = float(value)
                    except ValueError:
                        errors.append(f"row {number}: invalid numeric {column}={value!r}")
                    else:
                        if not math.isfinite(numeric):
                            errors.append(f"row {number}: non-finite numeric {column}={value!r}")
                elif type_name == "bool":
                    if value not in {"true", "false"}:
                        errors.append(f"row {number}: invalid boolean {column}={value!r}")
                elif type_name == "string":
                    if not value:
                        errors.append(f"row {number}: missing string {column}")
                else:
                    errors.append(f"row {number}: unsupported result type {type_name!r}")
            elif column in schema.numeric:
                if (value == "#N/A" and (
                        column in schema.optional_numeric_fields
                        or column in OPTIONAL_NUMERIC_ABSENCE.get(analytic, set())
                        or (fx_forward_settlement
                            and column in FX_FORWARD_SETTLEMENT_NUMERIC_ABSENCE))):
                    continue
                try:
                    numeric = float(value)
                except ValueError:
                    errors.append(f"row {number}: invalid numeric {column}={value!r}")
                    continue
                if not math.isfinite(numeric):
                    errors.append(f"row {number}: non-finite numeric {column}={value!r}")
            elif column in DATE_FIELDS.get(schema.name, DATE_FIELDS.get(analytic, set())):
                if value == "#N/A" and column in schema.optional_date_fields:
                    continue
                if value == "#N/A" and (
                        column in OPTIONAL_DATE_ABSENCE.get(analytic, set())
                        or (fx_forward_settlement
                            and column in FX_FORWARD_SETTLEMENT_DATE_ABSENCE)):
                    continue
                try:
                    parsed = date.fromisoformat(value)
                    if parsed.isoformat() != value:
                        raise ValueError("noncanonical date")
                except ValueError:
                    errors.append(f"row {number}: invalid date {column}={value!r}")
            elif column in getattr(schema, "integer_fields", ()):
                if not re.fullmatch(r"[0-9]+", value):
                    errors.append(f"row {number}: invalid integer {column}={value!r}")
            elif column in {"CashflowNo", "LegNo"}:
                if not re.fullmatch(r"[0-9]+", value):
                    errors.append(f"row {number}: invalid integer key {column}={value!r}")
            elif (not value and column not in OPTIONAL_EMPTY_TEXT.get(analytic, set())
                  and column not in schema.allow_empty_key_fields):
                errors.append(f"row {number}: missing required {column}")
            elif value == "#N/A" and column not in OPTIONAL_TEXT_ABSENCE.get(analytic, set()):
                errors.append(f"row {number}: unsupported absence {column}")
    return errors


def build_report_manifest(
    output_root: Path, active_analytics: list[dict[str, Any]], *,
    source_proven_empty_reports: frozenset[str] = frozenset(),
    additional_report_specs: tuple[dict[str, Any], ...] = (),
    schema_overrides: dict[str, ReportSchema] | None = None,
    schema_errors: dict[str, str] | None = None,
) -> dict[str, Any]:
    specs = _report_specs(active_analytics) + list(additional_report_specs)
    report_items: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    issues: list[str] = []
    used_source_empty_exceptions: set[str] = set()
    analytics_with_reports = {item["analytic"] for item in specs}
    for analytic in sorted({item["type"] for item in active_analytics}):
        if analytic not in analytics_with_reports:
            issues.append(f"active analytic {analytic!r} declares no output report filename")
    allowed_empty_names = {
        item["file"] for item in specs
        if item.get("schema_name") == "market_calibration_cashflows"
    }
    if not source_proven_empty_reports.issubset(allowed_empty_names):
        issues.append("source-proven empty report exception is outside the selected helper report")
    for spec in specs:
        if "configuration_error" in spec:
            issues.append(spec["configuration_error"])
            continue
        name = Path(spec["file"])
        lexical_candidate = Path(os.path.abspath(output_root / name))
        if (name.is_absolute() or ".." in name.parts
                or not lexical_candidate.is_relative_to(output_root.resolve())):
            issues.append(f"unsafe report path {spec['file']!r}")
            continue
        cursor = output_root.resolve()
        has_symlink = False
        for part in lexical_candidate.relative_to(output_root.resolve()).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                has_symlink = True
                break
        if has_symlink:
            issues.append(f"report path {spec['file']!r} traverses a symlink")
            continue
        candidate = lexical_candidate.resolve()
        if not candidate.is_relative_to(output_root.resolve()):
            issues.append(f"report path {spec['file']!r} resolves outside output root")
            continue
        if not candidate.is_file() or candidate.is_symlink():
            missing.append(spec)
            continue
        raw = candidate.read_bytes()
        item: dict[str, Any] = {
            **spec, "path": str(candidate), "sha256": sha256_bytes(raw), "bytes": len(raw),
            "status": "INCOMPLETE",
        }
        if spec.get("artifact_only"):
            artifact_format = spec.get("artifact_format")
            if not artifact_format:
                item.update({"artifact_status": "PRESENT_UNPARSED",
                             "validation_errors": [
                                 "source-declared simulation intermediate has no parser contract"]})
                issues.append(f"{spec['file']!r} is present but its simulation payload is unparsed")
                report_items.append(item)
                continue
            try:
                artifact_validation = inspect_ore_simulation_artifact(
                    candidate, str(artifact_format))
            except (OSError, ValueError, EOFError, UnicodeError) as exc:
                item.update({"artifact_status": "INVALID",
                             "validation_errors": [f"{type(exc).__name__}: {exc}"]})
                issues.append(f"{spec['file']!r} does not match its declared ORE artifact format")
            else:
                item.update({"status": "PASS", "artifact_status": "SCHEMA_PASS",
                             "artifact_validation": artifact_validation})
            report_items.append(item)
            continue
        try:
            with candidate.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = tuple(reader.fieldnames or ())
                rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as exc:
            item["parse_error"] = f"{type(exc).__name__}: {exc}"
            issues.append(f"could not parse {spec['file']!r}")
            report_items.append(item)
            continue
        item.update({"columns": list(columns), "row_count": len(rows)})
        schema_name = spec.get("schema_name", spec["analytic"])
        if schema_errors and schema_name in schema_errors:
            item["key_columns"] = "UNRESOLVED"
            item["key_status"] = "SOURCE_SCHEMA_UNRESOLVED"
            item["validation_errors"] = [schema_errors[schema_name]]
            issues.append(f"{spec['file']!r} source report schema could not be resolved")
            report_items.append(item)
            continue
        schema = (schema_overrides or {}).get(schema_name, REPORT_SCHEMAS.get(schema_name))
        if schema is None:
            item["key_columns"] = "UNDECLARED"
            item["key_status"] = "UNSUPPORTED_ANALYTIC_SCHEMA"
            issues.append(f"no declared report/key contract for {schema_name!r}")
        elif columns != schema.columns:
            item["key_columns"] = list(schema.keys)
            item["key_status"] = "HEADER_MISMATCH"
            issues.append(f"{spec['file']!r} header does not match schema v{schema.version}")
        else:
            item["key_columns"] = list(schema.keys)
            row_errors = _validate_report_rows(schema.name, schema, rows)
            key_rows = [tuple(row.get(key) or "" for key in schema.keys) for row in rows]
            unique = len(set(key_rows)) == len(key_rows)
            required_keys = set(schema.keys) - set(schema.allow_empty_key_fields)
            nonempty = all(all((bool(value.strip()) if key in required_keys else True)
                               for key, value in zip(schema.keys, key)) for key in key_rows)
            item["key_status"] = "PASS" if unique and nonempty else "MISSING_OR_DUPLICATE_KEYS"
            item["validation_errors"] = row_errors[:20]
            source_empty_exception = spec["file"] in source_proven_empty_reports
            if source_empty_exception and not rows:
                item["empty_report_exception"] = "source-proven empty helper report"
                used_source_empty_exceptions.add(spec["file"])
            item["status"] = (
                "PASS" if unique and nonempty
                and (rows or schema.allow_empty or source_empty_exception) and not row_errors
                else "INCOMPLETE")
            if item["status"] != "PASS":
                issues.append(f"{spec['file']!r} is empty or has invalid rows/keys")
        report_items.append(item)
    complete = bool(specs) and not missing and not issues and all(x["status"] == "PASS" for x in report_items)
    return {"complete": complete, "expected_report_count": len(specs), "missing": missing,
            "source_proven_empty_reports": sorted(used_source_empty_exceptions),
            "issues": issues, "reports": report_items}


def compare_recorded_example51(source: inventory.GitSource, case: dict[str, Any],
                               output_root: Path, active: list[dict[str, Any]]) -> dict[str, Any]:
    """Read pinned recorded output only after the independent CLI run finishes."""
    if case["entrypoint"] != "Examples/Legacy/Example_51/Input/ore.xml":
        return {"status": "NOT_APPLICABLE"}
    results = {}
    for spec in _report_specs(active):
        analytic, filename = spec["analytic"], spec["file"]
        recorded_path = f"{case['case_root']}/ExpectedOutput/{filename}"
        recorded = source.read(recorded_path)
        actual = (output_root / filename).read_bytes()
        with io.StringIO(recorded.decode("utf-8-sig")) as handle:
            reference_reader = csv.DictReader(handle)
            reference_columns = tuple(reference_reader.fieldnames or ())
            reference_rows = list(reference_reader)
        with io.StringIO(actual.decode("utf-8-sig")) as handle:
            actual_reader = csv.DictReader(handle)
            actual_columns = tuple(actual_reader.fieldnames or ())
            actual_rows = list(actual_reader)
        if len(reference_rows) != len(actual_rows) or not reference_rows:
            return {"status": "FAIL", "reason": f"{analytic} row multiplicity differs"}
        if not set(reference_columns).issubset(actual_columns):
            return {"status": "FAIL", "reason": f"{analytic} recorded columns are missing"}
        extra = tuple(column for column in actual_columns if column not in reference_columns)
        permitted_extra = (("EffectiveFloorVolatility", "EffectiveCapVolatility")
                           if analytic == "cashflow" else ())
        if extra != permitted_extra:
            return {"status": "FAIL", "reason": f"{analytic} unexpected extra columns {extra}"}
        if any(row[column] != "#N/A" for row in actual_rows for column in extra):
            return {"status": "FAIL", "reason": f"{analytic} extra fields have non-absence values"}
        mismatches = []
        max_numeric_error = 0.0
        for row_number, (left, right) in enumerate(zip(actual_rows, reference_rows), 1):
            for column in reference_columns:
                if left[column] == right[column]:
                    continue
                try:
                    gap = abs(float(left[column]) - float(right[column]))
                except (TypeError, ValueError):
                    gap = float("inf")
                if not math.isfinite(gap) or gap > 1e-8:
                    mismatches.append([row_number, column, left[column], right[column]])
                else:
                    max_numeric_error = max(max_numeric_error, gap)
        results[analytic] = {
            "status": "PASS" if not mismatches and (analytic != "npv" or recorded == actual)
            else "FAIL",
            "recorded_path": recorded_path,
            "recorded_sha256": sha256_bytes(recorded), "actual_sha256": sha256_bytes(actual),
            "byte_identical": recorded == actual, "row_count": len(actual_rows),
            "recorded_columns": len(reference_columns), "actual_columns": len(actual_columns),
            "extra_absence_columns": list(extra), "max_numeric_error": max_numeric_error,
            "declared_numeric_comparison_bound": 1e-8, "mismatches": mismatches[:20],
        }
    return {"status": "PASS" if results and all(row["status"] == "PASS" for row in results.values())
            else "FAIL", "reports": results,
            "comparison_phase": "after independent ordinary INGOT CLI completion; recorded output was never staged as input"}


def _parse_probe(entrypoint: Path) -> dict[str, Any]:
    if requires_fixing_aware_swap_contract(entrypoint):
        try:
            read_configured_eur_swap_request(entrypoint)
        except ValueError as exc:
            return {"status": "PARSE_UNSUPPORTED", "error": str(exc),
                    "route": "requires_fixing_aware_swap_contract"}
        return {"status": "ROUTED_HISTORICAL_CONTRACT",
                "reason": "ordinary engine selects the historical swap request boundary"}
    from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
    dispatch = dispatch_ore_capability(
        entrypoint, working_directory=entrypoint.parent.parent)
    if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
        return {"status": "PARSE_UNSUPPORTED", "error": dispatch.error,
                "route": dispatch.capability}
    if dispatch.status is EngineCapabilityStatus.RESOLVED:
        return {"status": "ROUTED_MINIMAL_SETUP_DIAGNOSTIC",
                "reason": "resolved ORE request matches the joint EUR/GBP diagnostic capability"}
    try:
        request = read_request(entrypoint)
        return {"status": "PARSED", "active_reports": sorted(request.reports),
                "portfolio_trade_count": len(request.portfolio)}
    except UnsupportedInputError as exc:
        return {"status": "PARSE_UNSUPPORTED", "error": str(exc)}
    except Exception as exc:  # record strict parser/runtime failures distinctly from unsupported scope
        return {"status": "EXECUTION_FAILURE", "error": f"{type(exc).__name__}: {exc}"}


def _run(command: list[str], cwd: Path, env: dict[str, str], timeout: int) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)
        return {"command": command, "cwd": str(cwd), "exit_code": proc.returncode,
                "elapsed_seconds": time.perf_counter() - start,
                "stdout": proc.stdout[-6000:], "stderr": proc.stderr[-6000:]}
    except subprocess.TimeoutExpired as exc:
        return {"command": command, "cwd": str(cwd), "exit_code": None,
                "elapsed_seconds": time.perf_counter() - start, "error": "TIMEOUT",
                "stdout": str(exc.stdout or "")[-3000:], "stderr": str(exc.stderr or "")[-3000:]}
    except OSError as exc:
        return {"command": command, "cwd": str(cwd), "exit_code": None,
                "elapsed_seconds": time.perf_counter() - start,
                "error": f"{type(exc).__name__}: {exc}"}


def _partial_csv_rows(output_root: Path, filename: str,
                      expected_columns: tuple[str, ...],
                      expected_row_count: int) -> list[list[str]]:
    path = output_root / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"MinimalSetup partial report is missing or unsafe: {filename}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if tuple(header or ()) != expected_columns:
                raise ValueError(f"{filename} header differs from the bounded source schema")
            rows = []
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(expected_columns):
                    raise ValueError(
                        f"{filename} row {row_number} width differs from its header")
                rows.append(row)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"{filename} is not valid CSV: {type(exc).__name__}: {exc}") from exc
    if len(rows) != expected_row_count:
        raise ValueError(
            f"{filename} row count {len(rows)} differs from expected {expected_row_count}")
    return rows


def _partial_number(value: str, filename: str, row_number: int, column: str,
                    *, allow_na: bool = False) -> float | None:
    if allow_na and value == "#N/A":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{filename} row {row_number} has invalid numeric {column}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{filename} row {row_number} has non-finite numeric {column}")
    return number


def _partial_date(value: str, filename: str, row_number: int, column: str,
                  *, allow_na: bool = False) -> date | None:
    if allow_na and value == "#N/A":
        return None
    try:
        result = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{filename} row {row_number} has invalid date {column}") from exc
    if result.isoformat() != value:
        raise ValueError(f"{filename} row {row_number} has noncanonical date {column}")
    return result


def _partial_unique_keys(rows: list[list[str]], filename: str,
                         key_indices: tuple[int, ...], *, allow_empty: bool = False) -> None:
    seen = set()
    for row_number, row in enumerate(rows, start=2):
        key = tuple(row[index] for index in key_indices)
        if not allow_empty and any(not value.strip() for value in key):
            raise ValueError(f"{filename} row {row_number} has an empty key")
        if key in seen:
            raise ValueError(f"{filename} row {row_number} duplicates report key {key}")
        seen.add(key)


def _validate_minimal_setup_partial_reports(
    output_root: Path, asof: date, metrics: dict[str, float],
    filenames: dict[str, str],
) -> None:
    npv_file=filenames["npv"]
    flow_file=filenames["cashflow"]
    curve_file=filenames["curves"]
    npv_rows = _partial_csv_rows(output_root, npv_file,
                                 MINIMAL_SETUP_PARTIAL_NPV_COLUMNS, 1)
    _partial_unique_keys(npv_rows, npv_file, (0,))
    npv = npv_rows[0]
    if (npv[0] != "Swap_20y" or npv[1] != "Swap" or npv[5] != "EUR"
            or npv[7] != "EUR" or npv[9] != "EUR"
            or npv[11] != "CPTY_A" or npv[12] != "CPTY_A"):
        raise ValueError(f"{npv_file} trade, currency or netting fields differ from MinimalSetup")
    maturity = _partial_date(npv[2], npv_file, 2, "Maturity")
    if maturity is None or maturity <= asof:
        raise ValueError(f"{npv_file} maturity must follow the source as-of date")
    maturity_time = _partial_number(npv[3], npv_file, 2, "MaturityTime")
    npv_value = _partial_number(npv[4], npv_file, 2, "NPV")
    npv_base = _partial_number(npv[6], npv_file, 2, "NPV(Base)")
    notional = _partial_number(npv[8], npv_file, 2, "Notional")
    notional_base = _partial_number(npv[10], npv_file, 2, "Notional(Base)")
    if (maturity_time is None or maturity_time <= 0
            or npv_value is None or npv_base is None or notional is None
            or notional_base is None
            or abs(npv_value - metrics["ordinary_npv"]) > 5.1e-7
            or abs(npv_value - npv_base) > 1e-12
            or abs(notional - 10_000_000.0) > 5e-3
            or abs(notional_base - 10_000_000.0) > 5e-3):
        raise ValueError(f"{npv_file} numeric values differ from the source-bound MinimalSetup result")

    flow_rows = _partial_csv_rows(output_root, flow_file,
                                  MINIMAL_SETUP_PARTIAL_FLOW_COLUMNS, 60)
    _partial_unique_keys(flow_rows, flow_file, (0, 3, 2))
    for row_number, row in enumerate(flow_rows, start=2):
        if (row[0] != "Swap_20y" or row[1] != "Swap" or row[7] != "EUR"
                or row[20] != "EUR" or row[5] not in {"Interest", "InterestProjected"}
                or any(not value for value in row)):
            raise ValueError(f"{flow_file} row {row_number} trade fields differ from MinimalSetup")
        cashflow_no = row[2]
        leg_no = row[3]
        if (not re.fullmatch(r"[0-9]+", cashflow_no)
                or not re.fullmatch(r"[0-9]+", leg_no)
                or int(cashflow_no) < 1 or int(leg_no) not in {0, 1}):
            raise ValueError(f"{flow_file} row {row_number} has an invalid cashflow key")
        pay_date = _partial_date(row[4], flow_file, row_number, "PayDate")
        start_date = _partial_date(row[10], flow_file, row_number, "AccrualStartDate")
        end_date = _partial_date(row[11], flow_file, row_number, "AccrualEndDate")
        fixing_date = _partial_date(row[13], flow_file, row_number, "fixingDate", allow_na=True)
        if (pay_date is None or start_date is None or end_date is None
                or start_date >= end_date or pay_date != end_date):
            raise ValueError(f"{flow_file} row {row_number} schedule dates are invalid")
        numeric = {
            "Amount": _partial_number(row[6], flow_file, row_number, "Amount"),
            "Coupon": _partial_number(row[8], flow_file, row_number, "Coupon"),
            "Accrual": _partial_number(row[9], flow_file, row_number, "Accrual"),
            "AccruedAmount": _partial_number(row[12], flow_file, row_number, "AccruedAmount"),
            "fixingValue": _partial_number(row[14], flow_file, row_number,
                                            "fixingValue", allow_na=True),
            "Notional": _partial_number(row[15], flow_file, row_number, "Notional"),
            "DiscountFactor": _partial_number(row[16], flow_file, row_number,
                                               "DiscountFactor"),
            "PresentValue": _partial_number(row[17], flow_file, row_number,
                                             "PresentValue"),
            "FXRate(Local-Base)": _partial_number(row[18], flow_file, row_number,
                                                  "FXRate(Local-Base)"),
            "PresentValue(Base)": _partial_number(row[19], flow_file, row_number,
                                                  "PresentValue(Base)"),
        }
        if any(value is None for key, value in numeric.items() if key != "fixingValue"):
            raise ValueError(f"{flow_file} row {row_number} has an invalid numeric value")
        if ((fixing_date is None) != (numeric["fixingValue"] is None)
                or (fixing_date is None) != (row[5] == "Interest")
                or any(row[index] != "#N/A" for index in (21, 22, 23, 24, 25, 26))):
            raise ValueError(f"{flow_file} row {row_number} fixing or option fields are invalid")
        accrual = numeric["Accrual"]
        notional = numeric["Notional"]
        discount = numeric["DiscountFactor"]
        fx = numeric["FXRate(Local-Base)"]
        present_value = numeric["PresentValue"]
        present_value_base = numeric["PresentValue(Base)"]
        if (accrual is None or accrual <= 0 or notional is None
                or abs(notional - 10_000_000.0) > 5e-5 or discount is None
                or not 0 < discount <= 1.00000001 or fx is None or abs(fx - 1.0) > 1e-12
                or present_value is None or present_value_base is None
                or abs(present_value_base - present_value * fx) > 2e-8):
            raise ValueError(f"{flow_file} row {row_number} violates numeric schedule invariants")

    curve_rows = _partial_csv_rows(output_root, curve_file,
                                   MINIMAL_SETUP_PARTIAL_CURVE_COLUMNS, 240)
    _partial_unique_keys(curve_rows, curve_file, (0, 1))
    previous_date = None
    for row_number, row in enumerate(curve_rows, start=2):
        if not row[0]:
            raise ValueError(f"{curve_file} row {row_number} has an empty tenor")
        current_date = _partial_date(row[1], curve_file, row_number, "Date")
        if current_date is None or (previous_date is not None and current_date <= previous_date):
            raise ValueError(f"{curve_file} row {row_number} dates are not strictly increasing")
        previous_date = current_date
        for column, value in zip(MINIMAL_SETUP_PARTIAL_CURVE_COLUMNS[2:], row[2:]):
            number = _partial_number(value, curve_file, row_number, column)
            if number is None or not 0 < number <= 1.00000001:
                raise ValueError(f"{curve_file} row {row_number} has invalid value for {column}")


def _validate_minimal_setup_partial_calibration(
    output_root: Path, *, requested: bool = True,
) -> None:
    if not requested:
        if any((output_root / name).exists() for name in (
                "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")):
            raise ValueError("disabled MinimalSetup market calibration emitted report files")
        return
    rows = _partial_csv_rows(
        output_root, "todaysmarketcalibration.csv",
        MINIMAL_SETUP_PARTIAL_CALIBRATION_COLUMNS, 222)
    _partial_unique_keys(rows, "todaysmarketcalibration.csv", (0, 1, 2, 3, 4, 5),
                         allow_empty=True)
    expected_counts = {
        ("yieldCurve", "EUR1D"): 44,
        ("yieldCurve", "GBP1D"): 44,
        ("yieldCurve", "EUR6M"): 58,
        ("yieldCurve", "GBP6M"): 58,
        ("fxVol", "EURGBP"): 10,
        ("irVol", "SwaptionVolatility/EUR/EUR_SWPTN"): 4,
        ("irVol", "SwaptionVolatility/GBP/GBP_SWPTN"): 4,
    }
    counts: Counter[tuple[str, str]] = Counter()
    for row_number, row in enumerate(rows, start=2):
        object_type, object_id, result_type, value_type = row[0], row[1], row[6], row[7]
        if not object_type or not object_id or not row[2]:
            raise ValueError(f"todaysmarketcalibration.csv row {row_number} has an empty identity")
        counts[(object_type, object_id)] += 1
        if result_type == "double":
            _partial_number(value_type, "todaysmarketcalibration.csv", row_number, "ResultValue")
        elif result_type == "bool":
            if value_type not in {"true", "false"}:
                raise ValueError(
                    f"todaysmarketcalibration.csv row {row_number} has invalid boolean ResultValue")
        elif result_type == "string":
            if not value_type.strip():
                raise ValueError(
                    f"todaysmarketcalibration.csv row {row_number} has empty string ResultValue")
        else:
            raise ValueError(
                f"todaysmarketcalibration.csv row {row_number} has unsupported ResultType")
    if dict(counts) != expected_counts:
        raise ValueError("todaysmarketcalibration.csv object row counts differ from source contract")
    _partial_csv_rows(output_root, "todaysmarketcalibration_cashflows.csv",
                      MINIMAL_SETUP_PARTIAL_CALIBRATION_CASHFLOW_COLUMNS, 0)


def _validate_minimal_setup_partial_diagnostics(
    output_root: Path, asof: date, path_count: int, metrics: dict[str, float],
) -> tuple[date, ...]:
    date_count = 82
    cube_rows = _partial_csv_rows(output_root, "ingot_compatibility_cube.csv",
                                  MINIMAL_SETUP_PARTIAL_CUBE_COLUMNS,
                                  1 + (date_count - 1) * path_count)
    sample_ids = [set() for _ in range(date_count)]
    date_by_index: dict[int, date] = {}
    seen = set()
    t0_value = None
    for row_number, row in enumerate(cube_rows, start=2):
        if row[0] != "Swap_20y" or row[1] != "CPTY_A" or row[7] != "EUR/numeraire":
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} identity/unit differs")
        if not re.fullmatch(r"[0-9]+", row[2]) or not re.fullmatch(r"[0-9]+", row[4]) \
                or not re.fullmatch(r"[0-9]+", row[5]):
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} has invalid integer keys")
        date_index, sample, depth = int(row[2]), int(row[4]), int(row[5])
        if not 0 <= date_index < date_count or depth != 0:
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} key is out of range")
        if (date_index == 0 and sample != 0) or (date_index > 0 and not 1 <= sample <= path_count):
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} sample is out of range")
        key = (row[0], row[1], date_index, sample, depth)
        if key in seen:
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} duplicates key {key}")
        seen.add(key)
        current_date = _partial_date(row[3], "ingot_compatibility_cube.csv",
                                     row_number, "Date")
        if current_date is None:
            raise ValueError(f"ingot_compatibility_cube.csv row {row_number} has no date")
        if date_index in date_by_index and date_by_index[date_index] != current_date:
            raise ValueError(f"ingot_compatibility_cube.csv date index {date_index} is inconsistent")
        date_by_index[date_index] = current_date
        sample_ids[date_index].add(sample)
        mark = _partial_number(row[6], "ingot_compatibility_cube.csv", row_number, "Value")
        if date_index == 0:
            t0_value = mark
    if set(date_by_index) != set(range(date_count)) or date_by_index[0] != asof:
        raise ValueError("ingot_compatibility_cube.csv date index coverage differs from source grid")
    ordered_dates = tuple(date_by_index[index] for index in range(date_count))
    if any(left >= right for left, right in zip(ordered_dates, ordered_dates[1:])):
        raise ValueError("ingot_compatibility_cube.csv dates are not strictly increasing")
    if sample_ids[0] != {0} or any(
            sample_ids[index] != set(range(1, path_count + 1))
            for index in range(1, date_count)):
        raise ValueError("ingot_compatibility_cube.csv sample keys are incomplete")
    if t0_value is None or cube_rows[0][6] != format(metrics["scenario_t0"], ".17g"):
        raise ValueError("ingot_compatibility_cube.csv t0 differs from the partial manifest")

    exposure_rows = _partial_csv_rows(output_root, "ingot_compatibility_exposure.csv",
                                      MINIMAL_SETUP_PARTIAL_EXPOSURE_COLUMNS, date_count)
    seen_dates = set()
    process_times = []
    for row_number, row in enumerate(exposure_rows, start=2):
        current_date = _partial_date(row[0], "ingot_compatibility_exposure.csv",
                                     row_number, "Date")
        if current_date is None or current_date in seen_dates or row[5] != "EUR/numeraire":
            raise ValueError(f"ingot_compatibility_exposure.csv row {row_number} has invalid key/unit")
        seen_dates.add(current_date)
        process_time = _partial_number(row[1], "ingot_compatibility_exposure.csv",
                                       row_number, "ProcessTime")
        epe = _partial_number(row[2], "ingot_compatibility_exposure.csv", row_number, "EPE")
        ene = _partial_number(row[3], "ingot_compatibility_exposure.csv", row_number, "ENE")
        pfe = _partial_number(row[4], "ingot_compatibility_exposure.csv", row_number, "PFE")
        if (process_time is None or epe is None or ene is None or pfe is None
                or min(epe, ene, pfe) < 0):
            raise ValueError(f"ingot_compatibility_exposure.csv row {row_number} has invalid values")
        process_times.append(process_time)
    if (tuple(sorted(seen_dates)) != ordered_dates or process_times[0] != 0.0
            or any(left >= right for left, right in zip(process_times, process_times[1:]))):
        raise ValueError("ingot_compatibility_exposure.csv dates or process times differ from grid")
    expected_epe0 = max(metrics["scenario_t0"], 0.0)
    expected_ene0 = max(-metrics["scenario_t0"], 0.0)
    first_exposure = exposure_rows[0]
    if (abs(float(first_exposure[2]) - expected_epe0) > 1e-10
            or abs(float(first_exposure[3]) - expected_ene0) > 1e-10
            or abs(float(first_exposure[4]) - expected_epe0) > 1e-10):
        raise ValueError("ingot_compatibility_exposure.csv t0 profile differs from the cube")
    return ordered_dates


def _validate_minimal_setup_joint_reports(
    output_root: Path, ordered_dates: tuple[date, ...], metrics: dict[str, float],
    high_precision_cube_sha256: str, float_cube_deflated_sha256: str,
    *, cube_file: str, scenario_file: str, raw_cube_file: str, net_cube_file: str,
) -> dict[str, Any]:
    """Check ORE schemas and reconcile rounded cubes/profiles to path diagnostics."""
    path_count = 1000
    cube_rows = 1 + (len(ordered_dates) - 1) * path_count
    npv_cube = read_ore_npv_cube(output_root / cube_file)
    scenario_data = read_ore_aggregation_scenario_data(output_root / scenario_file)
    expected_dates = ordered_dates[1:]
    if (npv_cube.asof != ordered_dates[0] or npv_cube.dates != expected_dates
            or npv_cube.ids != ("Swap_20y",) or npv_cube.samples != path_count
            or npv_cube.depth != 1 or npv_cube.uses_double_precision
            or npv_cube.scenario_generator_xml is None
            or npv_cube.store_flows is not False
            or npv_cube.store_credit_state_npvs != 0):
        raise ValueError("cube.csv.gz metadata differs from the source MinimalSetup run")
    if npv_cube.t0_values[0] != float(format(metrics["scenario_t0"], ".9g")):
        raise ValueError("cube.csv.gz t0 differs from the source NPV")
    generator = ET.fromstring(npv_cube.scenario_generator_xml)
    generator_parameters = generator.find("./Parameters")
    if generator.tag != "Simulation" or generator_parameters is None:
        raise ValueError("cube.csv.gz scenario-generator metadata is malformed")
    expected_generator = {
        "Calendar": "JoinHolidays(TARGET, UK settlement)",
        "DayCounter": "Actual/Actual (ISDA)",
        "Grid": "81,6M",
        "Sequence": "SobolBrownianBridge",
        "Seed": "42",
        "Samples": "1000",
        "Ordering": "Steps",
        "DirectionIntegers": "JoeKuoD7",
        "MporMode": "ActualDate",
    }
    if {name: (generator_parameters.findtext(f"./{name}") or "").strip()
            for name in expected_generator} != expected_generator:
        raise ValueError("cube.csv.gz scenario-generator settings differ from source")
    expected_scenario_keys = (
        (0, "EUR-EONIA"), (0, "EUR-EURIBOR-6M"), (2, ""),
    )
    if (scenario_data.dim_dates != len(expected_dates)
            or scenario_data.dim_samples != path_count
            or scenario_data.keys != expected_scenario_keys):
        raise ValueError("scenariodata.csv.gz dimensions or factors differ from source")
    numeraire_key = expected_scenario_keys.index((2, ""))
    if (not all(math.isfinite(float(value)) for value in scenario_data.values.flat)
            or any(float(value) <= 0 for value in
                   scenario_data.values[:, :, numeraire_key].flat)):
        raise ValueError("scenariodata.csv.gz has invalid fixing or numeraire values")

    cube_columns = ("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value")
    raw_rows = _partial_csv_rows(output_root, raw_cube_file, cube_columns, cube_rows)
    net_rows = _partial_csv_rows(output_root, net_cube_file, cube_columns, cube_rows)
    diagnostic_rows = _partial_csv_rows(
        output_root, "ingot_compatibility_cube.csv",
        MINIMAL_SETUP_PARTIAL_CUBE_COLUMNS, cube_rows)
    high_precision_marks = np.empty((len(ordered_dates), path_count), dtype=np.float64)
    for row_number, (raw, net, diagnostic) in enumerate(
            zip(raw_rows, net_rows, diagnostic_rows), start=2):
        if row_number == 2:
            expected_raw = ("Swap_20y", "CPTY_A", "0", ordered_dates[0].isoformat(), "0", "0")
            expected_net = ("CPTY_A", "", "0", ordered_dates[0].isoformat(), "0", "0")
        else:
            expected_raw = ("Swap_20y", "CPTY_A", diagnostic[2], diagnostic[3],
                            diagnostic[4], diagnostic[5])
            expected_net = ("CPTY_A", "", diagnostic[2], diagnostic[3],
                            diagnostic[4], diagnostic[5])
        if (tuple(raw[:6]) != expected_raw or tuple(net[:6]) != expected_net
                or raw[6] != net[6]):
            raise ValueError(f"rawcube.csv/netcube.csv row {row_number} keys or net values differ")
        raw_value = _partial_number(raw[6], "rawcube.csv", row_number, "Value")
        net_value = _partial_number(net[6], "netcube.csv", row_number, "Value")
        diagnostic_value = _partial_number(
            diagnostic[6], "ingot_compatibility_cube.csv", row_number, "Value")
        date_index = int(raw[2])
        sample = int(raw[4])
        high_precision_value = diagnostic_value
        if date_index == 0:
            # ORE's shared cube has N(0)=1 and stores t0 separately as double.
            expected_deflated = metrics["scenario_t0"]
            high_precision_marks[0, :] = high_precision_value
            if (diagnostic[6] != format(metrics["scenario_t0"], ".17g")
                    or npv_cube.t0_values[0] != float(format(high_precision_value, ".9g"))):
                raise ValueError("cube or diagnostic t0 differs from the exact ordinary NPV overlay")
        else:
            # NPVCube and rawcube both serialize the already-deflated mark;
            # the scenario numeraire is not applied a second time here.
            expected_deflated = float(npv_cube.values[0, date_index - 1, sample - 1, 0])
            high_precision_marks[date_index, sample - 1] = high_precision_value
            if float(np.float32(high_precision_value)) != expected_deflated:
                raise ValueError(
                    f"ingot_compatibility_cube.csv row {row_number} does not quantize to the ORE cube")
        expected_report_value = float(f"{expected_deflated:.4f}")
        if (raw_value is None or net_value is None or diagnostic_value is None
                or raw[6] != f"{expected_deflated:.4f}"
                or net[6] != raw[6]
                ):
            raise ValueError(f"rawcube.csv/netcube.csv row {row_number} differs from computed marks")
        if abs(raw_value - expected_report_value) > 1e-12:
            raise ValueError(f"rawcube.csv/netcube.csv row {row_number} float serialization differs")
    if sha256_bytes(high_precision_marks.tobytes(order="C")) != high_precision_cube_sha256:
        raise ValueError("high-precision diagnostic cube hash differs from its manifest")
    float_marks = np.asarray(high_precision_marks, dtype=np.float32).astype(float)
    float_marks[0, :] = high_precision_marks[0, :]
    if sha256_bytes(float_marks.tobytes(order="C")) != float_cube_deflated_sha256:
        raise ValueError("deflate-first float32 cube hash differs from its manifest")
    if (abs(float(raw_rows[0][6]) - metrics["scenario_t0"]) > 5.1e-5
            or abs(float(net_rows[0][6]) - metrics["scenario_t0"]) > 5.1e-5):
        raise ValueError("rawcube.csv/netcube.csv t0 differs from the source NPV")

    net_columns = (
        "#NettingSet", "Date", "Time", "EPE", "ENE", "PFE", "ExpectedCollateral",
        "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
    )
    trade_columns = (
        "#TradeId", "Date", "Time", "EPE", "ENE", "AllocatedEPE", "AllocatedENE",
        "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
    )
    xva_columns = (
        "#TradeId", "NettingSetId", "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP",
        "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP", "COLVA", "MVA", "OurKVACCR",
        "TheirKVACCR", "OurKVACVA", "TheirKVACVA", "CollateralFloor", "AllocatedCVA",
        "AllocatedDVA", "AllocationMethod", "BaselEPE", "BaselEEPE",
    )
    net_exposure = _partial_csv_rows(
        output_root, "exposure_nettingset_CPTY_A.csv", net_columns, len(ordered_dates))
    trade_exposure = _partial_csv_rows(
        output_root, "exposure_trade_Swap_20y.csv", trade_columns, len(ordered_dates))
    xva = _partial_csv_rows(output_root, "xva.csv", xva_columns, 2)
    diagnostic_exposure = _partial_csv_rows(
        output_root, "ingot_compatibility_exposure.csv",
        MINIMAL_SETUP_PARTIAL_EXPOSURE_COLUMNS, len(ordered_dates))
    for index, (net, trade, diagnostic) in enumerate(
            zip(net_exposure, trade_exposure, diagnostic_exposure)):
        row_number = index + 2
        if (net[0] != "CPTY_A" or trade[0] != "Swap_20y"
                or net[1] != ordered_dates[index].isoformat()
                or trade[1] != ordered_dates[index].isoformat()
                or diagnostic[0] != ordered_dates[index].isoformat()):
            raise ValueError(f"MinimalSetup exposure row {row_number} date or key differs")
        process_time = _partial_number(diagnostic[1], "ingot_compatibility_exposure.csv",
                                       row_number, "ProcessTime")
        report_time = _partial_number(net[2], "exposure_nettingset_CPTY_A.csv",
                                      row_number, "Time")
        trade_time = _partial_number(trade[2], "exposure_trade_Swap_20y.csv",
                                     row_number, "Time")
        if (process_time is None or report_time is None or trade_time is None
                or abs(process_time - report_time) > 5.1e-7
                or abs(process_time - trade_time) > 5.1e-7):
            raise ValueError(f"MinimalSetup exposure row {row_number} time differs from process grid")
        for diagnostic_index, net_index, trade_index in ((2, 3, 3), (3, 4, 4), (4, 5, 7)):
            expected = _partial_number(diagnostic[diagnostic_index],
                                       "ingot_compatibility_exposure.csv", row_number,
                                       MINIMAL_SETUP_PARTIAL_EXPOSURE_COLUMNS[diagnostic_index])
            net_value = _partial_number(net[net_index], "exposure_nettingset_CPTY_A.csv",
                                        row_number, net_columns[net_index])
            trade_value = _partial_number(trade[trade_index], "exposure_trade_Swap_20y.csv",
                                          row_number, trade_columns[trade_index])
            if (expected is None or net_value is None or trade_value is None
                    or abs(net_value - expected) > 5.1e-3
                    or abs(trade_value - net_value) > 0.51):
                raise ValueError(f"MinimalSetup exposure row {row_number} profile differs from cube")
    if (xva[0][0:2] != ["", "CPTY_A"]
            or xva[1][0:2] != ["Swap_20y", "CPTY_A"]):
        raise ValueError("xva.csv rows must contain the source netting set and trade")
    for index, row in enumerate(xva, start=2):
        cva = _partial_number(row[2], "xva.csv", index, "CVA")
        dva = _partial_number(row[3], "xva.csv", index, "DVA")
        if (cva is None or dva is None
                or abs(cva - metrics["cva"]) > 0.0051
                or abs(dva - metrics["dva_diagnostic_not_requested"]) > 0.0051):
            raise ValueError(f"xva.csv row {index} differs from computed endpoint XVA")
    return {
        "structural_report_validation": "PASS",
        "internal_numeric_consistency": "PASS",
        "native_numerical_acceptance": "NOT_RUN",
        "reports": {
            cube_file: {"schema": "ore_npv_cube", "status": "PASS",
                            "row_count": npv_cube.data_rows},
            scenario_file: {
                "schema": "ore_aggregation_scenario_data", "status": "PASS",
                "row_count": scenario_data.data_rows},
            raw_cube_file: {"schema": "rawcube", "status": "PASS",
                             "row_count": len(raw_rows)},
            net_cube_file: {"schema": "netcube", "status": "PASS",
                             "row_count": len(net_rows)},
            "exposure_nettingset_CPTY_A.csv": {
                "schema": "exposure_nettingset", "status": "PASS",
                "row_count": len(net_exposure)},
            "exposure_trade_Swap_20y.csv": {
                "schema": "exposure_trade", "status": "PASS",
                "row_count": len(trade_exposure)},
            "xva.csv": {"schema": "xva", "status": "PASS", "row_count": len(xva)},
        },
    }


def _validate_minimal_setup_partial_outputs(
    output_root: Path, entrypoint: Path, active: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a resolved MinimalSetup request without accepting it as full."""
    path = output_root / "ingot_compatibility_xva.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("resolved-request MinimalSetup partial manifest is missing or unsafe")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("MinimalSetup partial manifest must be a JSON object")
    source_sha = sha256_bytes(entrypoint.read_bytes())
    expected_requested = tuple(item["type"] for item in active)
    calibration_requested = _market_calibration_output_option(active)
    if calibration_requested is None:
        raise ValueError("MinimalSetup curves outputTodaysMarketCalibration is invalid")
    expected_calibration_reports = (
        ("todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")
        if calibration_requested else ())
    unexpected_calibration_files = (
        not calibration_requested and any(
            (output_root / name).exists() for name in (
                "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv")))
    blocked = manifest.get("blocked_analytics")
    if not isinstance(blocked, list) or any(
            not isinstance(item, list) or len(item) != 2
            or not all(isinstance(value, str) and value for value in item)
            for item in blocked):
        raise ValueError("MinimalSetup partial manifest has invalid blocked analytics")
    blocked_by_type = {item[0]: item[1] for item in blocked}
    calibration = manifest.get("market_calibration_manifest")
    expected_calibration = {
        "yield_curve_ids": ["EUR1D", "GBP1D", "EUR6M", "GBP6M"],
        "fx_vol_ids": ["EURGBP"],
        "ir_vol_ids": ["SwaptionVolatility/EUR/EUR_SWPTN",
                        "SwaptionVolatility/GBP/GBP_SWPTN"],
        "helper_cashflow_rows": 0,
    } if calibration_requested else None
    metrics = manifest.get("metrics_eur")
    required_metrics = ("ordinary_npv", "scenario_t0", "cva", "dva_diagnostic_not_requested")
    raw_hashes = manifest.get("raw_input_sha256")
    source_hashes = manifest.get("source_hashes")
    simulation_artifact_hashes = manifest.get("simulation_artifact_sha256")
    digest_values = (list(raw_hashes.values()) if isinstance(raw_hashes, dict) else [])
    digest_values += (list(source_hashes.values()) if isinstance(source_hashes, dict) else [])
    params_by_type={item["type"]:item["parameters"] for item in active}
    report_names={
        "npv":params_by_type["npv"]["outputFileName"],
        "cashflow":params_by_type["cashflow"]["outputFileName"],
        "curves":params_by_type["curves"]["outputFileName"],
    }
    simulation_names=params_by_type["simulation"]
    xva_names=params_by_type["xva"]
    cube_file=simulation_names["cubeFile"]
    scenario_file=simulation_names["aggregationScenarioDataFileName"]
    raw_cube_file=xva_names["rawCubeOutputFile"]
    net_cube_file=xva_names["netCubeOutputFile"]
    pathwise_reports = (
        raw_cube_file, net_cube_file, "exposure_nettingset_CPTY_A.csv",
        "exposure_trade_Swap_20y.csv", "xva.csv",
    )
    calibration_source_hashes = manifest.get("joint_calibration_source_sha256")
    state_hashes = manifest.get("joint_path_state_sha256")
    calibration_residuals = manifest.get("calibration_max_abs_price_residuals")
    selector_resolution = manifest.get("selector_resolution")
    resolved_source = ({key.removeprefix("resolved-source-"): value
                      for key, value in source_hashes.items()
                      if key.startswith("resolved-source-")}
                     if isinstance(source_hashes, dict) else {})
    raw_references = manifest.get("resolved_input_references")
    raw_inputs_ok = (
        isinstance(raw_hashes, dict) and isinstance(raw_references, dict)
        and set(raw_hashes) == set(raw_references) | {"ore.xml"}
        and raw_hashes.get("ore.xml") == source_sha
        and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for value in raw_hashes.values())
    )
    if raw_inputs_ok:
        try:
            raw_inputs_ok = all(
                isinstance(raw_references.get(name), str)
                and sha256_bytes(Path(raw_references[name]).read_bytes()) == digest
                for name, digest in raw_hashes.items() if name != "ore.xml")
        except OSError:
            raw_inputs_ok = False
    calibration_source_names = (
        "ore.xml", "simulation.xml", "curveconfig.xml", "conventions.xml",
        "todaysmarket.xml", "market_20160205_flat.txt",
    )
    calibration_source_ok = (
        isinstance(calibration_source_hashes, dict)
        and isinstance(selector_resolution, dict)
        and set(resolved_source) == MINIMAL_SETUP_PARTIAL_RAW_INPUTS
        and all(resolved_source.get(name) == raw_hashes.get(name)
                for name in MINIMAL_SETUP_PARTIAL_RAW_INPUTS)
        and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for value in (*resolved_source.values(), *calibration_source_hashes.values()))
        and all(calibration_source_hashes.get(f"eur-calibration/{name}") == raw_hashes.get(name)
                and calibration_source_hashes.get(f"gbp-calibration/{name}")
                    == raw_hashes.get(name)
                for name in calibration_source_names)
    )
    residuals_ok = (
        isinstance(calibration_residuals, dict)
        and set(calibration_residuals) == {"EUR", "GBP", "GBPEUR"}
        and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(float(value)) and 0 <= float(value) <= 1e-8
                for value in calibration_residuals.values())
    )
    state_hashes_ok = (
        isinstance(state_hashes, dict) and set(state_hashes) == {"EUR", "GBP", "GBPEUR"}
        and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for value in state_hashes.values())
    )
    simulation_artifact_hashes_ok = (
        manifest.get("simulation_artifact_source_commit")
        == "bf423b2bfe863914618ff8062a28c58038a0d0ab"
        and tuple(manifest.get("computed_simulation_intermediates", ()))
        == (cube_file, scenario_file)
        and isinstance(simulation_artifact_hashes, dict)
        and set(simulation_artifact_hashes) == {cube_file, scenario_file}
        and all(
            isinstance(simulation_artifact_hashes.get(name), str)
            and re.fullmatch(r"[0-9a-f]{64}", simulation_artifact_hashes[name])
            and simulation_artifact_hashes[name]
            == sha256_bytes((output_root / name).read_bytes())
            for name in (cube_file, scenario_file)
        )
    )
    if (manifest.get("schema") != "ingot-minimal-setup-ordinary-cli-diagnostic-v2"
            or manifest.get("source_ore_xml_sha256") != source_sha
            or manifest.get("run_id") != f"minimal-setup-ordinary:{source_sha}:1000:42"
            or tuple(manifest.get("requested_analytics", ())) != expected_requested
            or manifest.get("ordinary_request_complete") is not False
            or tuple(manifest.get("computed_deterministic_reports", ()))
            != ("npv", "cashflow", "curves")
            or tuple(manifest.get("computed_market_calibration_reports", ()))
            != expected_calibration_reports
            or unexpected_calibration_files
            or len(blocked_by_type) != len(blocked)
            or set(blocked_by_type) != {"simulation", "xva"}
            or any(not reason for reason in blocked_by_type.values())
            or calibration != expected_calibration
            or manifest.get("unavailable_report_details") != []
            or manifest.get("path_count") != 1000 or manifest.get("seed") != 42
            or manifest.get("native_ore_executable_run") is not False
            or manifest.get("reference_outputs_read") is not False
            or tuple(manifest.get("computed_pathwise_reports", ())) != pathwise_reports
            or not simulation_artifact_hashes_ok
            or manifest.get("sample_count_status") != "SAMPLE_COUNT_MATCH"
            or not raw_inputs_ok or not calibration_source_ok or not state_hashes_ok
            or not residuals_ok
            or not isinstance(metrics, dict)
            or any(not isinstance(metrics.get(key), (int, float))
                   or isinstance(metrics.get(key), bool)
                   or not math.isfinite(float(metrics[key])) for key in required_metrics)
            or metrics.get("cva", -1) < 0 or metrics.get("dva_diagnostic_not_requested", -1) < 0
            or abs(float(metrics.get("ordinary_npv", 0))
                   - float(metrics.get("scenario_t0", 0))) > 1e-8
            or not isinstance(raw_hashes, dict) or raw_hashes.get("ore.xml") != source_sha
            or not isinstance(source_hashes, dict)
            or not isinstance(manifest.get("raw_mark_cube_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", manifest.get("raw_mark_cube_sha256", ""))
            or not isinstance(manifest.get("deflated_cube_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", manifest.get("deflated_cube_sha256", ""))
            or manifest.get("high_precision_diagnostic_cube_sha256")
               != manifest.get("deflated_cube_sha256")
            or not isinstance(manifest.get("float_cube_deflated_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", manifest.get("float_cube_deflated_sha256", ""))
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in digest_values)
            or manifest.get("process_clock") != "Actual/Actual (ISDA)"
            or manifest.get("calibration_clock") != "ACT/360"
            or manifest.get("source_curve_clock") != "EUR ACT/360; GBP ACT/365F"
            or manifest.get("source_observation_grid")
               != "81x6M EUR/GBP; joint IR:EUR, IR:GBP and FX:GBPEUR factors"
            or not isinstance(manifest.get("computed_pathwise_diagnostic"), str)
            or "joint EUR/GBP/GBPEUR LGM paths" not in manifest["computed_pathwise_diagnostic"]
            or "native XVA parity not established" not in manifest["computed_pathwise_diagnostic"]
            or not isinstance(manifest.get("report_status"), str)
            or "fresh native comparison and full ORE acceptance remain gated"
               not in manifest["report_status"]):
        raise ValueError("MinimalSetup partial manifest differs from the bounded source contract")
    setup = ET.parse(entrypoint).getroot()
    asof_text = (setup.findtext("./Setup/Parameter[@name='asofDate']") or "").strip()
    asof = _partial_date(asof_text, "ore.xml", 1, "asofDate")
    if asof is None:
        raise ValueError("MinimalSetup source as-of date is missing")
    typed_metrics = {key: float(metrics[key]) for key in required_metrics}
    _validate_minimal_setup_partial_reports(
        output_root, asof, typed_metrics, report_names)
    _validate_minimal_setup_partial_calibration(
        output_root, requested=calibration_requested)
    ordered_dates = _validate_minimal_setup_partial_diagnostics(
        output_root, asof, int(manifest["path_count"]), typed_metrics)
    from ingot.adapters.report_inputs.minimal_setup_analytic_contract import (
        minimal_setup_analytic_report_contract,
    )
    analytic_contract = minimal_setup_analytic_report_contract(
        entrypoint.parent,
        diagnostic_dva_eur=typed_metrics["dva_diagnostic_not_requested"])
    if manifest.get("analytic_report_contract") != analytic_contract:
        raise ValueError("MinimalSetup simulation/XVA request contract differs")
    pathwise_validation = _validate_minimal_setup_joint_reports(
        output_root, ordered_dates, typed_metrics,
        str(manifest.get("high_precision_diagnostic_cube_sha256", "")),
        str(manifest.get("float_cube_deflated_sha256", "")),
        cube_file=cube_file, scenario_file=scenario_file,
        raw_cube_file=raw_cube_file, net_cube_file=net_cube_file)
    full_manifest = build_report_manifest(
        output_root, active,
        source_proven_empty_reports=(
            frozenset({"todaysmarketcalibration_cashflows.csv"})
            if calibration_requested else frozenset()),
        additional_report_specs=(
            {"analytic":"xva", "parameter":"exposureProfiles",
             "file":"exposure_nettingset_CPTY_A.csv",
             "schema_name":"exposure_nettingset"},
            {"analytic":"xva", "parameter":"exposureProfilesByTrade",
             "file":"exposure_trade_Swap_20y.csv",
             "schema_name":"exposure_trade"},
        ))
    full_manifest["analytic_report_contract"] = analytic_contract
    full_manifest["pathwise_diagnostic_validation"] = pathwise_validation
    full_manifest["acceptance_separation"] = {
        "report_schema_validation":"PASS",
        "internal_numeric_consistency":"PASS",
        "native_numerical_acceptance":"NOT_RUN",
        "full_requested_analytics":"NOT_ACHIEVED",
    }
    if (full_manifest.get("complete") is not True or full_manifest.get("missing")
            or full_manifest.get("issues")):
        raise ValueError("MinimalSetup source-format report artifacts are incomplete or invalid")
    return manifest, full_manifest


def _partial_diagnostic_validation_metadata() -> dict[str, Any]:
    return {
        "partial_diagnostic_schema_validated": True,
        "partial_diagnostic_validation_scope": MINIMAL_SETUP_PARTIAL_VALIDATION_SCOPE,
        "partial_diagnostic_independent_numeric_validation": "NOT_PERFORMED",
    }


def _ingot_lane(source: inventory.GitSource, case: dict[str, Any], lane_root: Path,
                python: Path, timeout: int, *, derived: bool,
                compare_recorded: bool = False) -> dict[str, Any]:
    try:
        staged = stage_case(source, case, lane_root, derived_pricing_only=derived)
    except Exception as exc:
        return {"status": "PARSE_UNSUPPORTED", "stage_error": f"{type(exc).__name__}: {exc}"}
    examples_root = lane_root / "Examples"
    case_rel = PurePosixPath(case["case_root"]).relative_to("Examples")
    case_root = examples_root / case_rel
    entry_rel = PurePosixPath(case["entrypoint"]).relative_to(case["case_root"])
    entrypoint = case_root / entry_rel
    active = _analytics_from_file(entrypoint)
    try:
        _validated_input_directory(entrypoint, case_root, examples_root)
    except ValueError as exc:
        return {"status": "PARSE_UNSUPPORTED", "input_path_error": str(exc),
                "staging": staged}
    parse = _parse_probe(entrypoint)
    payload: dict[str, Any] = {"staging": staged, "parse": parse,
                               "requested_scope": "PRICING_ONLY" if derived else "ORIGINAL_FULL_REQUEST",
                               "active_analytics": [x["type"] for x in active]}
    if parse["status"] == "PARSE_UNSUPPORTED":
        payload["status"] = "PARSE_UNSUPPORTED"
        return payload
    if parse["status"] not in {"PARSED", "ROUTED_HISTORICAL_CONTRACT",
                               "ROUTED_MINIMAL_SETUP_DIAGNOSTIC"}:
        payload["status"] = "EXECUTION_FAILURE"
        return payload
    try:
        output_root = _output_directory(entrypoint, case_root, examples_root)
    except ValueError as exc:
        payload.update({"status": "PARSE_UNSUPPORTED", "output_path_error": str(exc)})
        return payload
    env = dict(os.environ)
    env.pop("INGOT_NATIVE_ORACLE", None)
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONNOUSERSITE"] = "1"
    command = [str(python), "-m", "ingot", str(entry_rel)]
    run = _run(command, case_root, env, timeout)
    payload["execution"] = run
    if parse["status"] == "ROUTED_MINIMAL_SETUP_DIAGNOSTIC":
        if run.get("exit_code") != 2:
            payload["status"] = "EXECUTION_FAILURE"
            payload["error"] = "MinimalSetup simulation/XVA request remains incomplete until numerical acceptance"
            return payload
        try:
            partial_manifest, full_manifest = _validate_minimal_setup_partial_outputs(
                output_root, entrypoint, active)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            payload["status"] = "INCOMPLETE_REPORT_MANIFEST"
            payload["manifest_error"] = f"{type(exc).__name__}: {exc}"
            return payload
        if compare_recorded:
            payload["recorded_minimal_setup_xva_diagnostic"] = (
                _compare_minimal_setup_recorded_xva(source, case, output_root))
        payload["status"] = "INCOMPLETE_REQUESTED_ANALYTICS"
        payload["accepted_as_full_example"] = False
        payload.update(_partial_diagnostic_validation_metadata())
        payload["partial_diagnostic_manifest"] = partial_manifest
        payload["report_manifest"] = full_manifest
        return payload
    if run.get("exit_code") != 0:
        payload["status"] = "EXECUTION_FAILURE"
        return payload
    schema_overrides: dict[str, ReportSchema] = {}
    schema_errors: dict[str, str] = {}
    if any(item.get("type") == "curves" for item in active):
        try:
            schema_overrides["curves"] = _source_selected_curves_schema(
                entrypoint, case_root, examples_root)
        except (OSError, ValueError, ET.ParseError) as exc:
            schema_errors["curves"] = f"{type(exc).__name__}: {exc}"
    manifest = build_report_manifest(
        output_root, active, schema_overrides=schema_overrides,
        schema_errors=schema_errors,
    )
    payload["report_manifest"] = manifest
    if compare_recorded and not derived and manifest["complete"]:
        payload["recorded_comparison"] = compare_recorded_example51(
            source, case, output_root, active)
    if derived:
        payload["status"] = "PRICING_ONLY" if manifest["complete"] else "INCOMPLETE_REPORT_MANIFEST"
        payload["accepted_as_full_example"] = False
        payload["derived_pricing_only_report_manifest_complete"] = manifest["complete"]
    elif manifest["complete"]:
        payload["status"] = "ACCEPTED_COMPLETE_REPORT_MANIFEST"
        payload["accepted_as_full_example"] = True
    else:
        payload["status"] = "INCOMPLETE_REPORT_MANIFEST"
        payload["accepted_as_full_example"] = False
    return payload


def _pythonore_lane(source: inventory.GitSource, case: dict[str, Any], lane_root: Path,
                    python: Path, pyroot: Path, expected_commit: str, timeout: int,
                    *, derived: bool) -> dict[str, Any]:
    try:
        actual = subprocess.check_output(["git", "-C", str(pyroot), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"status": "ENVIRONMENT_BLOCKED", "error": f"cannot probe PythonORE pin: {exc}"}
    if actual != expected_commit:
        return {"status": "ENVIRONMENT_BLOCKED", "expected_commit": expected_commit,
                "actual_commit": actual}
    dirty = subprocess.run(["git", "-C", str(pyroot), "status", "--porcelain"],
                           capture_output=True, text=True, check=False).stdout
    if dirty.strip():
        return {"status": "ENVIRONMENT_BLOCKED", "reason": "pinned PythonORE checkout is dirty"}
    try:
        staged = stage_case(source, case, lane_root, derived_pricing_only=derived)
    except Exception as exc:
        return {"status": "PARSE_UNSUPPORTED", "stage_error": f"{type(exc).__name__}: {exc}"}
    examples_root = lane_root / "Examples"
    case_rel = PurePosixPath(case["case_root"]).relative_to("Examples")
    case_root = examples_root / case_rel
    entry_rel = PurePosixPath(case["entrypoint"]).relative_to(case["case_root"])
    entrypoint = case_root / entry_rel
    active = _analytics_from_file(entrypoint)
    try:
        selector_projection = _normalize_minimal_setup_pythonore_selector(
            source.commit, case, entrypoint)
    except (OSError, ET.ParseError, ValueError) as exc:
        return {"status": "REFERENCE_INPUT_BLOCKED",
                "reference_input_error": f"{type(exc).__name__}: {exc}",
                "staging": staged, "pin": expected_commit}
    if selector_projection is not None:
        staged["effective_xml_sha256"] = selector_projection["projected_entrypoint_sha256"]
        staged["staged_input_sha256"][case["entrypoint"]] = selector_projection[
            "projected_entrypoint_sha256"]
    try:
        _validated_input_directory(entrypoint, case_root, examples_root)
    except ValueError as exc:
        return {"status": "PARSE_UNSUPPORTED", "input_path_error": str(exc),
                "staging": staged, "pin": expected_commit}
    output_root = lane_root / "Generated" / "pythonore"
    env = dict(os.environ)
    env.pop("INGOT_NATIVE_ORACLE", None)
    env["PYTHONPATH"] = str(pyroot / "src")
    command = [str(python), "-m", "pythonore.apps.ore_snapshot_cli", str(entry_rel),
               "--engine", "python", "--price", "--output-root", str(output_root)]
    execution = _run(command, case_root, env, timeout)
    payload: dict[str, Any] = {"staging": staged, "pin": expected_commit,
                               "root": str(pyroot), "execution": execution,
                               "active_analytics": [item["type"] for item in active]}
    if execution.get("exit_code") != 0:
        if "input-only rates pricing supports exactly one vanilla swap" in execution.get("stderr", ""):
            payload["status"] = "REFERENCE_SCOPE_UNSUPPORTED"
            payload["scope_blocker"] = "the pinned PythonORE input-only pricing adapter supports exactly one vanilla swap"
        else:
            payload["status"] = "EXECUTION_FAILURE"
        return payload
    if selector_projection is not None:
        payload["reference_input_projection"] = selector_projection
    case_output_root = (output_root / PurePosixPath(case["case_root"]).name).resolve()
    manifest = build_report_manifest(case_output_root, active)
    payload["report_manifest"] = manifest
    payload["status"] = "PRICING_ONLY" if derived and manifest["complete"] else (
        "INCOMPLETE_REPORT_MANIFEST" if not manifest["complete"] else
        "ACCEPTED_COMPLETE_REPORT_MANIFEST")
    return payload


def compare_manifests(ingot: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    left_manifest = ingot.get("report_manifest", {})
    right_manifest = reference.get("report_manifest", {})
    if not left_manifest.get("complete") or not right_manifest.get("complete"):
        return {"status": "DIAGNOSTIC_ONLY", "reason": "complete report manifests are required"}
    by_analytic: dict[str, dict[str, Any]] = {}
    for item in right_manifest.get("reports", []):
        by_analytic.setdefault(item["analytic"], {})[item["parameter"]] = item
    comparisons = []
    for left in left_manifest.get("reports", []):
        right = by_analytic.get(left["analytic"], {}).get(left["parameter"])
        if right is None:
            return {"status": "FAIL", "reason": f"missing reference report {left['analytic']}/{left['parameter']}"}
        schema = REPORT_SCHEMAS.get(left["analytic"])
        if schema is None:
            return {"status": "DIAGNOSTIC_ONLY", "reason": f"no report schema for {left['analytic']}"}
        tolerances = {name: (field.atol, field.rtol) for name, field in schema.numeric.items()}
        result = compare_csv(Path(left["path"]), Path(right["path"]),
                             key_columns=schema.keys, numeric_columns=tuple(schema.numeric),
                             tolerances=tolerances)
        comparisons.append({"analytic": left["analytic"], "file": left["file"],
                            "row_count": result.row_count,
                            "max_absolute_error": result.max_absolute_error,
                            "contract": schema.to_dict()})
    return {"status": "PASS", "comparisons": comparisons}


def _normalize_minimal_setup_pythonore_selector(
    source_commit: str, case: dict[str, Any], entrypoint: Path,
) -> dict[str, Any] | None:
    """Resolve equivalent selected roles to PythonORE's explicit default view."""
    from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
    dispatch = dispatch_ore_capability(
        entrypoint, working_directory=entrypoint.parent.parent)
    if dispatch.status is EngineCapabilityStatus.NOT_APPLICABLE:
        return None
    if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
        raise ValueError(dispatch.error or "invalid MinimalSetup ORE request")
    if source_commit != MINIMAL_SETUP_SOURCE_COMMIT:
        raise ValueError("MinimalSetup PythonORE selector projection requires the pinned ORE source commit")
    request=dispatch.request
    if not request.simulation_active:
        return None
    raw = entrypoint.read_bytes()
    root = ET.fromstring(raw)
    selected = tuple((node.get("name", ""), (node.text or "").strip())
                     for node in root.findall("./Markets/Parameter"))
    if set(name for name,_ in selected) != set(request.selected_markets):
        raise ValueError("MinimalSetup ORE market roles differ from the resolved request")
    for node in root.findall("./Markets/Parameter"):
        node.text = "default"
    projected = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    entrypoint.write_bytes(projected)
    source_digest=sha256_bytes(raw)
    return {
        "status": "SOURCE_BOUNDED_REFERENCE_VIEW",
        "source_commit": source_commit,
        "source_entrypoint_sha256": source_digest,
        "source_markets_selectors": [list(row) for row in selected],
        "pythonore_resolved_markets_selectors": [[name, "default"] for name, _ in selected],
        "resolved_market_mappings":request.resolved_market_signature,
        "reason": "Selected ORE roles were checked against the same resolved object mappings before projecting the explicit default selector.",
        "projected_entrypoint_sha256": sha256_bytes(projected),
    }


def _normalize_minimal_setup_xva_aggregate_key(payload: bytes) -> bytes:
    """Give the blank ORE netting aggregate row a stable comparison key."""
    stream = io.StringIO(payload.decode("utf-8-sig"), newline="")
    rows = list(csv.reader(stream, strict=True))
    if not rows or not rows[0] or rows[0][0] != "#TradeId":
        raise ValueError("MinimalSetup xva.csv has no ORE TradeId header")
    if any(len(row) != len(rows[0]) for row in rows[1:]):
        raise ValueError("MinimalSetup xva.csv contains a malformed row")
    for row in rows[1:]:
        if row[0] == "":
            row[0] = "<NETTING_SET_AGGREGATE>"
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue().encode("utf-8")


def _compare_minimal_setup_recorded_xva(
    source: inventory.GitSource, case: dict[str, Any], output_root: Path,
) -> dict[str, Any]:
    """Compare computed XVA to recorded ORE rows as diagnostics, never acceptance."""
    reference_path = f"{case['case_root']}/ExpectedOutput/xva.csv"
    if reference_path not in source.files:
        return {"classification": "DIAGNOSTIC_ONLY", "status": "NOT_AVAILABLE",
                "reference_path": reference_path, "native_numerical_acceptance": "NOT_RUN"}
    candidate_path = output_root / "xva.csv"
    if candidate_path.is_symlink() or not candidate_path.is_file():
        raise ValueError("computed MinimalSetup xva.csv is missing or unsafe")
    reference_raw = source.read(reference_path)
    candidate_raw = candidate_path.read_bytes()
    try:
        reference = _normalize_minimal_setup_xva_aggregate_key(reference_raw)
        candidate = _normalize_minimal_setup_xva_aggregate_key(candidate_raw)
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        return {"classification": "DIAGNOSTIC_ONLY", "status": "STRUCTURAL_MISMATCH",
                "reference_path": reference_path, "error": str(exc),
                "native_numerical_acceptance": "NOT_RUN"}
    schema = REPORT_SCHEMAS["xva"]
    strict_tolerances = {name: (field.atol, field.rtol)
                         for name, field in schema.numeric.items()}
    with tempfile.TemporaryDirectory(prefix="minimal-setup-recorded-xva-") as temporary:
        reference_file = Path(temporary) / "recorded-xva.csv"
        candidate_file = Path(temporary) / "computed-xva.csv"
        reference_file.write_bytes(reference)
        candidate_file.write_bytes(candidate)
        try:
            comparison = compare_csv(
                reference_file, candidate_file, key_columns=schema.keys,
                numeric_columns=tuple(schema.numeric), tolerances=strict_tolerances)
            numeric_status = "WITHIN_REPORT_TOLERANCES"
        except ComparisonError:
            wide_tolerances = {name: (1e300, 0.0) for name in schema.numeric}
            try:
                comparison = compare_csv(
                    reference_file, candidate_file, key_columns=schema.keys,
                    numeric_columns=tuple(schema.numeric), tolerances=wide_tolerances)
            except ComparisonError as exc:
                return {
                    "classification": "DIAGNOSTIC_ONLY", "status": "STRUCTURAL_MISMATCH",
                    "reference_path": reference_path,
                    "reference_sha256": sha256_bytes(reference_raw),
                    "candidate_sha256": sha256_bytes(candidate_raw),
                    "error": str(exc), "native_numerical_acceptance": "NOT_RUN",
                }
            numeric_status = "DIFFERS_FROM_RECORDED"
    return {
        "classification": "DIAGNOSTIC_ONLY", "status": numeric_status,
        "reference_path": reference_path, "reference_commit": source.commit,
        "reference_sha256": sha256_bytes(reference_raw),
        "candidate_sha256": sha256_bytes(candidate_raw),
        "structural_schema_and_keys": "PASS",
        "numeric_tolerance_status": numeric_status,
        "max_absolute_error_by_column_eur": comparison.max_absolute_error,
        "comparison_tolerances": {name: list(value)
                                   for name, value in strict_tolerances.items()},
        "empty_trade_id_key_normalization": "<NETTING_SET_AGGREGATE>",
        "reason": "Historical rows are compared after pricing; the INGOT path model and calibration are not native-equivalent.",
        "native_numerical_acceptance": "NOT_RUN",
    }


def _numerical_acceptance_evidence(
    records: list[dict[str, Any]], *, compare_recorded: bool,
    compare_pythonore: bool, reference_lanes: list[str],
) -> dict[str, Any]:
    """Summarize actual numerical comparisons without treating missing evidence as success."""
    case_evidence: list[dict[str, Any]] = []
    recorded_results: list[str] = []
    pythonore_results: list[str] = []
    derived_results: list[str] = []
    derived_expected_count = 0
    any_comparison_ran = False

    for case in records:
        original = case.get("ingot_original", {})
        original_complete = original.get("status") == "ACCEPTED_COMPLETE_REPORT_MANIFEST"
        entrypoint = str(case.get("entrypoint", ""))
        is_example51 = "Examples/Legacy/Example_51/Input/ore.xml" in entrypoint
        required_statuses: list[str | None] = []
        evidence_basis: list[str] = []

        recorded_status = "NOT_RUN"
        recorded_xva_diagnostic = original.get("recorded_minimal_setup_xva_diagnostic", {})
        recorded_xva_status = "NOT_RUN"
        if recorded_xva_diagnostic:
            recorded_xva_status = recorded_xva_diagnostic.get("status", "NOT_RUN")
            if recorded_xva_status != "NOT_AVAILABLE":
                any_comparison_ran = True
                evidence_basis.append("RECORDED_MINIMAL_SETUP_XVA_DIAGNOSTIC_ONLY")
        if compare_recorded:
            comparison = original.get("recorded_comparison", {})
            recorded_status = comparison.get("status", "NOT_RUN")
            if recorded_status not in {"PASS", "FAIL", "NOT_APPLICABLE", "NOT_RUN"}:
                recorded_status = "NOT_RUN"
            if recorded_status in {"PASS", "FAIL"}:
                any_comparison_ran = True
                recorded_results.append(recorded_status)
            if is_example51:
                required_statuses.append(recorded_status if original_complete else None)
                if recorded_status in {"PASS", "FAIL"}:
                    evidence_basis.append("RECORDED_OUTPUT_DIAGNOSTIC")

        pythonore_status = "NOT_RUN"
        pythonore_derived_status = "NOT_RUN"
        if compare_pythonore:
            reference_results = case.get("pythonore_reference_lanes", {})
            input_lane = case.get("pythonore_reference_input_lane")
            lane_statuses = []
            derived_lane_statuses = []
            if input_lane == "DERIVED_PRICING_ONLY":
                derived_expected_count += len(reference_lanes)
            for lane_name in reference_lanes:
                comparison = reference_results.get(lane_name, {}).get("comparison", {})
                status = comparison.get("status")
                if status in {"PASS", "FAIL"}:
                    any_comparison_ran = True
                    lane_statuses.append(status)
                    if input_lane == "ORIGINAL_RAW_XML" and original_complete:
                        pythonore_results.append(status)
                    elif input_lane == "DERIVED_PRICING_ONLY":
                        derived_results.append(status)
                        derived_lane_statuses.append(status)
                else:
                    lane_statuses.append("NOT_RUN")

            if input_lane == "ORIGINAL_RAW_XML" and original_complete:
                required_statuses.extend(lane_statuses)
                if lane_statuses and all(status == "PASS" for status in lane_statuses):
                    pythonore_status = "PASS"
                    evidence_basis.append("PYTHONORE_ORIGINAL_RAW_COMPARISON")
                elif any(status == "FAIL" for status in lane_statuses):
                    pythonore_status = "FAIL"
                elif any(status in {"PASS", "FAIL"} for status in lane_statuses):
                    pythonore_status = "INCOMPLETE"
            elif input_lane == "DERIVED_PRICING_ONLY":
                if "FAIL" in derived_lane_statuses:
                    pythonore_derived_status = "FAIL"
                elif derived_lane_statuses and all(
                        status == "PASS" for status in lane_statuses):
                    pythonore_derived_status = "PASS"
                elif derived_lane_statuses:
                    pythonore_derived_status = "INCOMPLETE"

        required_comparison_exists = bool(required_statuses)
        required_all_pass = required_comparison_exists and all(
            status == "PASS" for status in required_statuses)
        required_any_failed = any(status == "FAIL" for status in required_statuses)
        if required_any_failed:
            case_status = "FAIL"
        elif original_complete and required_all_pass:
            case_status = "PASS"
        elif recorded_xva_diagnostic and recorded_xva_status != "NOT_AVAILABLE":
            case_status = "NOT_ACHIEVED"
        elif not any(status in {"PASS", "FAIL"} for status in required_statuses):
            case_status = (
                "NOT_ACHIEVED" if pythonore_derived_status != "NOT_RUN"
                else "NOT_RUN")
        else:
            case_status = "NOT_ACHIEVED"

        case_evidence.append({
            "entrypoint": entrypoint,
            "original_report_manifest_status": "PASS" if original_complete else "NOT_ACHIEVED",
            "recorded_output_diagnostic_status": recorded_status,
            "recorded_minimal_setup_xva_diagnostic_status": recorded_xva_status,
            "recorded_minimal_setup_xva_max_absolute_error_eur":
                recorded_xva_diagnostic.get("max_absolute_error_by_column_eur", {}),
            "pythonore_original_raw_comparison_status": pythonore_status,
            "pythonore_derived_pricing_only_comparison_status": pythonore_derived_status,
            "numerical_acceptance_basis": evidence_basis,
            "numerical_acceptance_status": case_status,
            "fresh_matched_native_acceptance_status": "NOT_RUN",
        })

    if any(item["numerical_acceptance_status"] == "FAIL" for item in case_evidence):
        numerical_status = "FAIL"
    elif case_evidence and all(
            item["numerical_acceptance_status"] == "PASS" for item in case_evidence):
        numerical_status = "PASS"
    elif not any_comparison_ran:
        numerical_status = "NOT_RUN"
    else:
        numerical_status = "NOT_ACHIEVED"

    def aggregate(results: list[str], *, enabled: bool, all_not_applicable: bool = False) -> str:
        if not enabled:
            return "NOT_RUN"
        if "FAIL" in results:
            return "FAIL"
        if "PASS" in results:
            return "PASS"
        if all_not_applicable:
            return "NOT_APPLICABLE"
        return "NOT_RUN"

    recorded_statuses = [
        str(case.get("ingot_original", {}).get("recorded_comparison", {}).get("status", "NOT_RUN"))
        for case in records
    ]
    recorded_aggregate = aggregate(
        recorded_results, enabled=compare_recorded,
        all_not_applicable=bool(recorded_statuses)
        and all(status == "NOT_APPLICABLE" for status in recorded_statuses))
    minimal_setup_xva_recorded = next((
        item["recorded_minimal_setup_xva_diagnostic_status"]
        for item in case_evidence
        if item["recorded_minimal_setup_xva_diagnostic_status"] != "NOT_RUN"), "NOT_RUN")
    pythonore_aggregate = aggregate(pythonore_results, enabled=compare_pythonore)
    if "FAIL" in derived_results:
        derived_aggregate = "FAIL"
    elif derived_results and len(derived_results) == derived_expected_count:
        derived_aggregate = "PASS"
    elif derived_results:
        derived_aggregate = "INCOMPLETE"
    else:
        derived_aggregate = "NOT_RUN"

    return {
        "numerical_acceptance_status": numerical_status,
        "numerical_acceptance_scope": "all selected original XML requests and complete report manifests",
        "recorded_output_diagnostic_status": recorded_aggregate,
        "minimal_setup_xva_recorded_output_diagnostic_status": minimal_setup_xva_recorded,
        "pythonore_original_raw_comparison_status": pythonore_aggregate,
        "pythonore_derived_pricing_only_comparison_status": derived_aggregate,
        "fresh_matched_native_acceptance_status": "NOT_RUN",
        "numerical_evidence_by_case": case_evidence,
    }


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    source = inventory.GitSource(args.ore_root, args.commit)
    inventory_report = json.loads(Path(args.inventory).read_text(encoding="utf-8")) if args.inventory else inventory.build_inventory(source)
    if inventory_report["source"]["commit"] != source.commit:
        raise ValueError("inventory source commit does not match requested pinned ORE tree")
    by_path = {item["entrypoint"]: item for item in inventory_report["cases"]}
    selected = args.case or list(DEFAULT_MATRIX)
    missing = [path for path in selected if path not in by_path]
    if missing:
        raise ValueError(f"requested matrix entrypoints not in inventory: {missing}")
    python = Path(args.python).absolute()
    records = []
    with tempfile.TemporaryDirectory(prefix="ore-examples-fast-") as temp:
        temp_root = Path(temp)
        for index, path in enumerate(selected):
            case = by_path[path]
            case_result: dict[str, Any] = {
                "entrypoint": path,
                "case_id": f"ore-example-{index + 1}",
                "product_coverage": case.get("portfolio", {}),
                "requested_analytics": [item["type"] for item in case.get("active_analytics", [])],
                "inventory_dependency_closed": case.get("dependency_closed", False),
                "sensitivity": case.get("sensitivity", {"state": "N/A"}),
                "bermudan_exercise_review": case.get("exercise_penalty_fee_terms", []),
                "source_commit": source.commit,
            }
            original_root = temp_root / f"case-{index + 1}" / "ingot-original"
            original = _ingot_lane(source, case, original_root, python, args.timeout,
                                   derived=False, compare_recorded=args.compare_recorded)
            case_result["ingot_original"] = original
            native_executable = getattr(args, "native_ore", None)
            if native_executable and path == MINIMAL_SETUP_ENTRYPOINT:
                case_root = (original_root / "Examples"
                             / PurePosixPath(case["case_root"]).relative_to("Examples"))
                entry_rel = PurePosixPath(case["entrypoint"]).relative_to(case["case_root"])
                ingot_output_root = _output_directory(
                    case_root / entry_rel, case_root, original_root / "Examples")
                partial = original.get("partial_diagnostic_manifest", {})
                case_result["native_ore_reference"] = run_native_ore_reference(
                    source, case, temp_root / f"case-{index + 1}" / "native-ore-reference",
                    Path(native_executable),
                    Path(getattr(args, "native_source_root", None) or args.ore_root),
                    args.commit, args.timeout, stage_case, _output_directory,
                    ingot_output_root,
                    original.get("staging", {}).get("staged_input_sha256", {}),
                    partial.get("path_count"))
            derived = None
            if args.derive_pricing_only:
                has_nonpricing_analytics = any(
                    item["type"] not in {"npv", "cashflow"}
                    for item in case.get("active_analytics", [])
                )
                if has_nonpricing_analytics:
                    derived_root = temp_root / f"case-{index + 1}" / "ingot-derived-pricing"
                    derived = _ingot_lane(source, case, derived_root, python, args.timeout,
                                          derived=True)
                    case_result["ingot_derived_pricing_only"] = derived
                else:
                    case_result["ingot_derived_pricing_only"] = {
                        "status": "NOT_REQUIRED",
                        "reason": "the original XML already requests only NPV/cashflow",
                    }
            compare_source = None
            compare_derived = False
            if original.get("status") == "ACCEPTED_COMPLETE_REPORT_MANIFEST":
                compare_source = original
            elif derived and derived.get("status") == "PRICING_ONLY":
                compare_source = derived
                compare_derived = True
            if args.compare_pythonore and compare_source:
                references = {}
                for lane_name in args.reference_lane:
                    lane = REFERENCE_LANES[lane_name]
                    ref_root = temp_root / f"case-{index + 1}" / f"pythonore-{lane_name}"
                    references[lane_name] = _pythonore_lane(
                        source, case, ref_root, python, Path(lane["root"]), lane["commit"],
                        args.timeout, derived=compare_derived)
                    expected_reference_status = "PRICING_ONLY" if compare_derived else "ACCEPTED_COMPLETE_REPORT_MANIFEST"
                    if references[lane_name].get("status") == expected_reference_status:
                        references[lane_name]["comparison"] = compare_manifests(
                            compare_source, references[lane_name])
                case_result["pythonore_reference_input_lane"] = (
                    "DERIVED_PRICING_ONLY" if compare_derived else "ORIGINAL_RAW_XML")
                case_result["pythonore_reference_lanes"] = references
            else:
                case_result["pythonore_reference_lanes"] = {
                    "status": "NOT_RUN",
                    "reason": "no complete original or derived INGOT pricing report manifest"}
            original_complete = original.get("status") == "ACCEPTED_COMPLETE_REPORT_MANIFEST"
            original_reason = (original.get("parse", {}).get("error")
                               or original.get("stage_error")
                               or original.get("input_path_error")
                               or original.get("status"))
            if original.get("status") == "INCOMPLETE_REQUESTED_ANALYTICS":
                partial = original["partial_diagnostic_manifest"]
                blocked = dict(partial["blocked_analytics"])
                report_by_analytic: dict[str, list[dict[str, Any]]] = {}
                for item in original.get("report_manifest", {}).get("reports", []):
                    report_by_analytic.setdefault(item.get("analytic", ""), []).append(item)
                outcomes = {}
                for kind in case_result["requested_analytics"]:
                    if kind in blocked:
                        status, reason = "BLOCKED_BY_SCOPE", blocked[kind]
                    elif kind in report_by_analytic:
                        reports = report_by_analytic[kind]
                        failed = [item for item in reports if item.get("status") != "PASS"]
                        if not failed:
                            status, reason = (
                                "REPORT_SCHEMA_PASS_IN_PARTIAL_RUN",
                                "all reports for this analytic pass schema checks; the full requested manifest remains incomplete")
                        else:
                            details = []
                            for item in failed:
                                detail = "; ".join(item.get("validation_errors", []))
                                if not detail:
                                    detail = str(item.get("key_status") or item.get("status")
                                                 or "report validation incomplete")
                                details.append(f"{item.get('file', '<unknown>')}: {detail}")
                            status, reason = "REPORT_SCHEMA_INCOMPLETE", "; ".join(details)
                    else:
                        status, reason = "UNSUPPORTED", original_reason
                    outcomes[kind] = {"status": status, "reason": reason}
                case_result["requested_analytic_outcomes"] = outcomes
            else:
                case_result["requested_analytic_outcomes"] = {
                    kind: {"status": ("SUPPORTED_COMPLETE" if original_complete else
                                      "EXECUTION_FAILURE" if original.get("status") == "EXECUTION_FAILURE"
                                      else "UNSUPPORTED"),
                           "reason": None if original_complete else original_reason}
                    for kind in case_result["requested_analytics"]
                }
            case_result["derived_pricing_status"] = (
                derived.get("status") if derived else "NOT_REQUIRED")
            records.append(case_result)

    status_counts = Counter(
        lane.get("status", "UNKNOWN")
        for case in records for lane in
        ([case.get("ingot_original", {})] +
         ([case.get("ingot_derived_pricing_only", {})] if "ingot_derived_pricing_only" in case else []))
    )
    numerical_acceptance = _numerical_acceptance_evidence(
        records, compare_recorded=args.compare_recorded,
        compare_pythonore=args.compare_pythonore, reference_lanes=args.reference_lane)
    native_results = [case.get("native_ore_reference", {}) for case in records
                      if case.get("native_ore_reference", {}).get("status")
                      not in {None, "NOT_APPLICABLE"}]
    if not native_results:
        numerical_acceptance["fresh_matched_native_diagnostic_status"] = "NOT_RUN"
        numerical_acceptance["fresh_matched_native_acceptance_status"] = "NOT_RUN"
    else:
        native_complete = all(result.get("status") == "KEYED_DIAGNOSTIC_COMPLETE"
                              for result in native_results)
        numerical_acceptance["fresh_matched_native_diagnostic_status"] = (
            "COMPLETE" if native_complete else "INCOMPLETE")
        native_exact = native_complete and all(
            result.get("parity_status") == "EXACT_REPORT_PARITY"
            and result.get("raw_input_closure_matches_ingot")
            and result.get("path_count", {}).get("all_equal")
            for result in native_results)
        original_complete = all(
            case.get("ingot_original", {}).get("status") ==
            "ACCEPTED_COMPLETE_REPORT_MANIFEST"
            for case in records if case.get("native_ore_reference", {}).get("status")
            not in {None, "NOT_APPLICABLE"})
        numerical_acceptance["fresh_matched_native_acceptance_status"] = (
            "PASS" if native_exact and original_complete else
            "NOT_ACHIEVED" if native_complete else "INCOMPLETE")
    for case, evidence in zip(records, numerical_acceptance["numerical_evidence_by_case"]):
        case["numerical_evidence"] = evidence
    recognized_lane_statuses = {
        "PRICING_ONLY", "ACCEPTED_COMPLETE_REPORT_MANIFEST", "PARSE_UNSUPPORTED",
        "INCOMPLETE_REPORT_MANIFEST", "INCOMPLETE_REQUESTED_ANALYTICS",
        "EXECUTION_FAILURE", "NOT_REQUIRED",
    }
    matrix_classified = all(
        lane.get("status") in recognized_lane_statuses
        for case in records for lane in
        ([case.get("ingot_original", {})] +
         ([case.get("ingot_derived_pricing_only", {})]
          if "ingot_derived_pricing_only" in case else [])))
    harness_completed = matrix_classified and all(
        case.get("ingot_original", {}).get("status") in recognized_lane_statuses
        for case in records)
    return {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "HARNESS_COMPLETED" if matrix_classified else "HARNESS_INCOMPLETE",
        "harness_completed": harness_completed,
        **numerical_acceptance,
        "source": {**_source_provenance(),
                   "ore_repository": source.repo, "ore_commit": source.commit,
                   "working_tree_read": False, "python": sys.version,
                   "platform": platform.platform(),
                   "pythonore_interpreter": str(python), "QuantLib": _quantlib_version()},
        "runner": {"path": "scripts/run_ore_examples_fast.py",
                   "sha256": sha256_bytes(Path(__file__).read_bytes()),
                   "command": list(sys.argv),
                   "report_contracts": _report_contract_manifest(
                       [by_path[path] for path in selected]),
                   "reference_pins": {name: item["commit"]
                                      for name, item in REFERENCE_LANES.items()}},
        "method": {"bounded_entrypoint_count": len(records),
                   "full_corpus_execution": False,
                   "input_staging": "only recursively resolved raw blobs from the pinned Examples git tree; separate copy per engine/lane",
                   "outputs_and_references_in_inputs": False,
                   "native_ore_requested": bool(getattr(args, "native_ore", None)),
                   "native_ore_invoked": any(
                       case.get("native_ore_reference", {}).get("native_executable_invoked", False)
                       for case in records),
                   "derived_lane": "explicitly retains only active NPV/cashflow analytics; never represents full original analytics",
                   "acceptance": "full-example acceptance requires every requested analytic output, exact header/key contract, row count and SHA-256 in a complete report manifest"},
        "status_counts": dict(sorted(status_counts.items())),
        "cases": records,
    }


def _quantlib_version() -> str | None:
    try:
        import QuantLib as ql
        return ql.__version__
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-root", default=DEFAULT_ORE_ROOT)
    parser.add_argument("--commit", default=inventory.ORE_COMMIT)
    parser.add_argument("--inventory", help="prebuilt inventory JSON; must use the same full source commit")
    parser.add_argument("--python", default=DEFAULT_INGOT_PYTHON,
                        help="Python 3.12.13 / QuantLib 1.44 interpreter")
    parser.add_argument("--case", action="append", help="repeat for a bounded original ore*.xml entrypoint")
    parser.add_argument("--derive-pricing-only", action="store_true",
                        help="run a separate derived lane that explicitly disables non-NPV/cashflow analytics")
    parser.add_argument("--compare-pythonore", action="store_true",
                        help="compare derived pricing-only outputs with pinned PythonORE subprocess lanes")
    parser.add_argument("--compare-recorded", action="store_true",
                        help="after ordinary CLI completion, compare accepted original Example51 reports with pinned recorded output")
    parser.add_argument("--reference-lane", choices=tuple(REFERENCE_LANES), action="append",
                        help="repeat; defaults to both pinned historical and current lanes")
    parser.add_argument("--native-ore", type=Path,
                        help="optional pinned native ORE executable; MinimalSetup keyed comparison only")
    parser.add_argument("--native-source-root", type=Path,
                        help="source checkout/build root for --native-ore; defaults to --ore-root")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("ore-examples-fast.json"))
    args = parser.parse_args()
    if args.compare_pythonore and not args.derive_pricing_only:
        parser.error("--compare-pythonore requires the separate --derive-pricing-only lane")
    if args.native_source_root and not args.native_ore:
        parser.error("--native-source-root requires --native-ore")
    if not args.reference_lane:
        args.reference_lane = ["historical", "current"]
    report = run_matrix(args)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "numerical_acceptance_status": report["numerical_acceptance_status"],
                      "recorded_output_diagnostic_status": report["recorded_output_diagnostic_status"],
                      "minimal_setup_xva_recorded_output_diagnostic_status":
                          report["minimal_setup_xva_recorded_output_diagnostic_status"],
                      "pythonore_derived_pricing_only_comparison_status":
                          report["pythonore_derived_pricing_only_comparison_status"],
                      "fresh_matched_native_acceptance_status":
                          report["fresh_matched_native_acceptance_status"],
                      "fresh_matched_native_diagnostic_status":
                          report["fresh_matched_native_diagnostic_status"],
                      "cases": len(report["cases"]),
                      "status_counts": report["status_counts"], "output": str(args.output)},
                     sort_keys=True))
    return 0 if report["harness_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
