#!/usr/bin/env python3
"""Inventory committed ORE Examples XML inputs without checking them out or running ORE."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any


ORE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
DEFAULT_ORE_ROOT = "/Users/gordonlee/Documents/Engine"
SUPPORTED_FAST_ANALYTICS = {"npv", "cashflow"}
OUTPUT_PARAM_FRAGMENTS = ("output", "report", "cube", "scenario", "jacobi")
FILE_PARAM_SUFFIXES = ("file", "filename", "files")
SENSITIVITY_EXCLUDED_SECTIONS = {
    "ParConversionExcludes",
    "CrossGammaFilter",
    "ComputeGamma",
    "UseSpreadedTermStructures",
}
RATE_PRODUCTS = {
    "swap", "fra", "capfloor", "swaption", "crosscurrencyswap",
    "forwardrateagreement", "ccs", "xccybasis", "deposit", "bond",
    "bondforward", "future", "fixedratebond", "floatratebond", "iborcouponbond",
}
FX_PRODUCTS = {"fxforward", "fxoption", "fxdigitaloption", "fxswap", "fxbarrieroption"}
_TERM_RE = re.compile(r"model|csa|collateral|mpor|exercise|bermudan|penalty|fee", re.I)
_SECONDARY_RE = re.compile(r"muni|municipal|spread.?curve|curve.?ratio|ratio", re.I)
RUNTIME_INTERMEDIATE_PARAMETERS = {
    "cubefile", "scenariofile", "rawcubeoutputfile", "netcubeoutputfile",
    "aggregationscenariodatafilename",
}


@dataclass(frozen=True)
class GitFile:
    path: str
    mode: str
    oid: str


class GitSource:
    """Read only committed blobs from one pinned repository tree."""

    def __init__(self, repo: str, commit: str):
        self.repo = repo
        self.commit = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", f"{commit}^{{commit}}"], text=True
        ).strip()
        records = subprocess.check_output(
            ["git", "-C", repo, "ls-tree", "-r", "-z", "--full-tree", self.commit, "Examples"]
        )
        self.files: dict[str, GitFile] = {}
        for raw in records.split(b"\0"):
            if not raw:
                continue
            metadata, path_bytes = raw.split(b"\t", 1)
            mode, kind, oid = metadata.decode("ascii").split()
            if kind == "blob":
                path = path_bytes.decode("utf-8", errors="surrogateescape")
                self.files[path] = GitFile(path, mode, oid)
        self._blob_cache: dict[str, bytes] = {}

    def read(self, path: str) -> bytes:
        record = self.files[path]
        if record.mode == "120000":
            raise ValueError(f"symlink input is not followed: {path}")
        if record.oid not in self._blob_cache:
            self._blob_cache[record.oid] = subprocess.check_output(
                ["git", "-C", self.repo, "cat-file", "blob", record.oid]
            )
        return self._blob_cache[record.oid]


def _active_analytics(root: ET.Element) -> list[dict[str, Any]]:
    result = []
    analytics = root.find("./Analytics")
    if analytics is None:
        return result
    for node in analytics.findall("./Analytic"):
        params = {p.get("name", ""): (p.text or "").strip()
                  for p in node.findall("./Parameter")}
        if params.get("active", "N").upper() == "Y":
            result.append({"type": node.get("type", "").strip().lower(),
                           "parameters": {k: v for k, v in params.items() if k != "active"}})
    return result


def _setup_parameters(root: ET.Element) -> dict[str, str]:
    setup = root.find("./Setup")
    return {p.get("name", ""): (p.text or "").strip()
            for p in (setup.findall("./Parameter") if setup is not None else [])}


def _case_root(entrypoint: str) -> str:
    parts = PurePosixPath(entrypoint).parts
    try:
        input_index = parts.index("Input")
    except ValueError:
        return str(PurePosixPath(entrypoint).parent)
    return PurePosixPath(*parts[:input_index]).as_posix()


def _safe_join(base: str, value: str) -> str | None:
    candidate = PurePosixPath(value)
    if candidate.is_absolute():
        return None
    normalized = posixpath.normpath(posixpath.join(base, value))
    if normalized == "Examples" or normalized.startswith("Examples/"):
        return normalized
    return None


def _is_file_parameter(name: str, value: str = "") -> bool:
    lowered = name.lower()
    if not any(lowered.endswith(suffix) for suffix in FILE_PARAM_SUFFIXES):
        return False
    if value.strip().casefold() in {"y", "n", "yes", "no", "true", "false"}:
        return False
    return True


def _is_output_parameter(name: str, value: str = "") -> bool:
    lowered = name.lower()
    return lowered == "logfile" or ("output" in lowered and _is_file_parameter(name, value))


def _is_report_file_parameter(name: str, value: str) -> bool:
    lowered = name.lower()
    return bool(value and _is_file_parameter(name, value) and "output" in lowered)


def _resolve_input(
    value: str,
    *,
    bases: tuple[str, ...],
    source: GitSource,
) -> tuple[str | None, str]:
    if not value:
        return None, "empty"
    if PurePosixPath(value).is_absolute():
        return None, "absolute_path"
    for base in bases:
        candidate = _safe_join(base, value)
        if candidate and candidate in source.files:
            if source.files[candidate].mode == "120000":
                return None, "symlink"
            return candidate, "resolved"
    return None, "not_found_in_pinned_examples_tree"


def _element_path_map(root: ET.Element) -> dict[int, str]:
    paths: dict[int, str] = {id(root): f"/{root.tag}"}

    def visit(parent: ET.Element) -> None:
        seen: Counter[str] = Counter()
        for child in list(parent):
            seen[child.tag] += 1
            paths[id(child)] = f"{paths[id(parent)]}/{child.tag}[{seen[child.tag]}]"
            visit(child)
    visit(root)
    return paths


def _term_records(root: ET.Element, file_path: str, pattern: re.Pattern[str], limit: int = 240) -> list[dict[str, Any]]:
    paths = _element_path_map(root)
    records: list[dict[str, Any]] = []
    for node in root.iter():
        tag_hit = pattern.search(node.tag)
        attr_hit = any(pattern.search(key) or pattern.search(value)
                       for key, value in node.attrib.items())
        text = (node.text or "").strip()
        text_hit = bool(text and pattern.search(text))
        if not (tag_hit or attr_hit or text_hit):
            continue
        record: dict[str, Any] = {"file": file_path, "xpath": paths[id(node)], "tag": node.tag}
        if node.attrib:
            record["attributes"] = dict(sorted(node.attrib.items()))
        if text:
            record["text"] = text[:256]
        records.append(record)
        if len(records) >= limit:
            break
    return records


def _portfolio_summary(root: ET.Element | None) -> dict[str, Any]:
    if root is None:
        return {"trade_count": None, "trade_types": [], "leg_types": [], "currencies": [],
                "products_available": False}
    trades = root.findall(".//Trade")
    trade_types = sorted({(n.text or "").strip() for n in root.findall(".//TradeType") if n.text})
    leg_types = sorted({(n.text or "").strip() for n in root.findall(".//LegType") if n.text})
    currencies = sorted({(n.text or "").strip() for n in root.findall(".//Currency") if n.text})
    return {"trade_count": len(trades), "trade_types": trade_types, "leg_types": leg_types,
            "currencies": currencies, "products_available": True}


def _risk_categories(config: ET.Element) -> list[str]:
    return sorted({child.tag for child in list(config)
                   if child.tag not in SENSITIVITY_EXCLUDED_SECTIONS})


def _sensitivity_control_sections(config: ET.Element) -> list[str]:
    return sorted({child.tag for child in list(config)
                   if child.tag in SENSITIVITY_EXCLUDED_SECTIONS})


def _is_exercise_penalty_or_fee(record: dict[str, Any]) -> bool:
    searchable = " ".join([
        record.get("tag", ""), record.get("text", ""),
        *record.get("attributes", {}).keys(),
        *record.get("attributes", {}).values(),
    ]).casefold()
    return "penalty" in searchable or ("exercise" in searchable and "fee" in searchable)


def _sensitivity_config_detail(config: ET.Element, config_path: str) -> dict[str, Any]:
    path_map = _element_path_map(config)
    bump_fields = {"ShiftType", "ShiftSize", "ShiftTenors", "ShiftExpiries", "ShiftStrikes",
                   "ShiftTerms", "ShiftQuotes", "ShiftNodes", "ShiftDates", "ShiftScheme"}
    risk_dimensions = []
    for node in config.iter():
        values = {child.tag: (child.text or "").strip() for child in list(node)
                  if child.tag in bump_fields}
        if not values:
            continue
        identifier = dict(sorted(node.attrib.items()))
        risk_dimensions.append({"xpath": path_map[id(node)], "risk_factor": node.tag,
                                "identifier": identifier, "bump": values})
    fields = []
    for node in config.iter():
        if not node.tag:
            continue
        lowered = node.tag.lower()
        if any(token in lowered for token in ("scheme", "method", "gamma", "delta", "cross", "zero", "quote", "par")):
            value = (node.text or "").strip()
            fields.append({"xpath": path_map[id(node)], "tag": node.tag, "text": value,
                           "attributes": dict(sorted(node.attrib.items()))})
    categories = _risk_categories(config)
    has_par = any("par" in item.lower() for item in categories) or any(
        node.tag.lower() == "parconversion" for node in config.iter())
    has_zero = any("zero" in item.lower() for item in categories) or any(
        "zero" in node.tag.lower() for node in config.iter())
    has_quote = any("quote" in item.lower() for item in categories) or any(
        "quote" in node.tag.lower() for node in config.iter())
    return {
        "path": config_path,
        "root_element": config.tag,
        "risk_factor_categories": categories,
        "control_sections": _sensitivity_control_sections(config),
        "risk_dimensions": risk_dimensions,
        "par_zero_quote_risk": {
            "par": "DECLARED" if has_par else "NOT_DECLARED",
            "zero": "DECLARED" if has_zero else "NOT_DECLARED",
            "quote": "DECLARED" if has_quote else "NOT_DECLARED",
        },
        "scheme_delta_gamma_fields": fields,
        "report_keys": "NOT_IN_INPUT_XML; require actual report header/key contract before acceptance",
    }


def _simulation_market_nodes(xml_files: list[tuple[str, ET.Element]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    selected_tags = {"market", "yieldcurves", "indices", "swapindices", "fxspots",
                     "fxvolatilities", "swaptionvolatilities", "capfloorvolatilities",
                     "creditcurves", "defaultcurves", "equities", "equityvolatilities",
                     "commodities", "commodityvolatilities", "survivalprobabilities"}
    for path, root in xml_files:
        if root.tag.casefold() != "simulation" and "simulation" not in path.casefold():
            continue
        path_map = _element_path_map(root)
        for node in root.iter():
            if node.tag.casefold() not in selected_tags:
                continue
            children = []
            for child in list(node):
                values = [(leaf.text or "").strip() for leaf in child.iter()
                          if len(leaf) == 0 and (leaf.text or "").strip()]
                children.append({"tag": child.tag, "attributes": dict(sorted(child.attrib.items())),
                                 "values": values[:60]})
            records.append({"file": path, "xpath": path_map[id(node)], "tag": node.tag,
                            "attributes": dict(sorted(node.attrib.items())),
                            "children": children})
            if len(records) >= 800:
                return records
    return records


def _curve_fixing_summary(source: GitSource, dependencies: list[dict[str, Any]]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    fixing_inputs: list[dict[str, Any]] = []
    interesting_tags = {"discountingcurve", "yieldcurve", "index", "fxspot", "swapindex",
                        "curveid", "curveconfig", "curve", "convention", "daycounter",
                        "calendar", "businessdayconvention", "paymentconvention", "fixingdays"}
    for dependency in dependencies:
        path = dependency["path"]
        raw = source.read(path)
        if path.lower().endswith(".xml"):
            try:
                root = ET.fromstring(raw)
            except ET.ParseError:
                continue
            for node in root.iter():
                if node.tag.casefold() not in interesting_tags:
                    continue
                text = (node.text or "").strip()
                record = {"file": path, "tag": node.tag}
                if node.attrib:
                    record["attributes"] = dict(sorted(node.attrib.items()))
                if text:
                    record["text"] = text[:160]
                for child in list(node):
                    value = (child.text or "").strip()
                    if value:
                        record.setdefault("children", {})[child.tag] = value[:160]
                nodes.append(record)
        elif "fixing" in path.casefold():
            lines = [line.strip() for line in raw.decode("utf-8", errors="replace").splitlines()
                     if line.strip() and not line.lstrip().startswith(("#", "//"))]
            fixing_inputs.append({"path": path, "sha256": dependency["sha256"],
                                  "bytes": len(raw), "nonempty_line_count": len(lines),
                                  "sample_lines": lines[:5]})
    return {"configuration_nodes": nodes[:1000], "fixing_inputs": fixing_inputs}


def _normalize_xml_for_fingerprint(root: ET.Element) -> bytes:
    clone = ET.fromstring(ET.tostring(root, encoding="utf-8"))
    for parent in clone.iter():
        for child in list(parent):
            if child.tag == "Parameter" and _is_output_parameter(
                    child.get("name", ""), (child.text or "").strip()):
                parent.remove(child)
            elif child.tag == "Parameter" and child.get("name", "").lower() in {
                    "inputpath", "outputpath"}:
                parent.remove(child)
    return ET.tostring(clone, encoding="utf-8")


def build_inventory(source: GitSource) -> dict[str, Any]:
    entrypoints = sorted(
        path for path in source.files
        if PurePosixPath(path).name.lower().startswith("ore") and path.lower().endswith(".xml")
    )
    records: list[dict[str, Any]] = []
    sensitivity_configs: dict[str, dict[str, Any]] = {}
    fingerprint_members: dict[str, list[str]] = defaultdict(list)
    analytics_counts: Counter[str] = Counter()
    example_counts: Counter[str] = Counter()

    for entry in entrypoints:
        example = PurePosixPath(entry).parts[1] if len(PurePosixPath(entry).parts) > 2 else "(root)"
        example_counts[example] += 1
        record: dict[str, Any] = {
            "entrypoint": entry,
            "example": example,
            "case_root": _case_root(entry),
            "source_commit": source.commit,
            "source_xml_sha256": hashlib.sha256(source.read(entry)).hexdigest(),
        }
        try:
            root = ET.fromstring(source.read(entry))
        except (ET.ParseError, ValueError) as exc:
            record.update({"inventory_status": "PARSE_UNSUPPORTED", "parse_error": str(exc),
                           "static_ingot_analytics_status": "NOT_CLASSIFIED",
                           "active_analytics": [], "raw_dependency_closure": [],
                           "dependency_resolution": []})
            records.append(record)
            continue

        setup = _setup_parameters(root)
        active = _active_analytics(root)
        active_types = sorted({item["type"] for item in active if item["type"]})
        analytics_counts.update(active_types)
        case_root = record["case_root"]
        input_path = setup.get("inputPath", "Input")
        input_root = _safe_join(case_root, input_path)
        if input_root is None:
            input_root = case_root
        entry_dir = str(PurePosixPath(entry).parent)
        bases = (input_root, entry_dir, case_root, "Examples")
        closure: dict[str, set[str]] = defaultdict(set)
        references: list[dict[str, str]] = []
        queue: list[tuple[str, str]] = []
        runtime_artifacts: list[dict[str, str]] = []
        unresolved: list[dict[str, str]] = []

        def add_reference(name: str, value: str, *, bases_for_value: tuple[str, ...], owner: str) -> None:
            if not value:
                return
            resolved, reason = _resolve_input(value, bases=bases_for_value, source=source)
            ref = {"owner": owner, "parameter": name, "value": value,
                   "status": reason}
            if resolved:
                ref["path"] = resolved
                closure[resolved].add(f"{owner}:{name}")
                if resolved.lower().endswith(".xml") and resolved != entry:
                    queue.append((resolved, owner + ":" + name))
            elif name.lower() in RUNTIME_INTERMEDIATE_PARAMETERS:
                ref["status"] = "runtime_generated_or_not_in_raw_inputs"
                runtime_artifacts.append({"owner": owner, "parameter": name, "value": value})
            else:
                unresolved.append(ref)
            references.append(ref)

        for name, value in setup.items():
            if _is_file_parameter(name, value) and not _is_output_parameter(name, value):
                add_reference(name, value, bases_for_value=bases, owner="Setup")
        for analytic in active:
            for name, value in analytic["parameters"].items():
                if _is_file_parameter(name, value) and not _is_output_parameter(name, value):
                    add_reference(name, value, bases_for_value=bases, owner="Analytics." + analytic["type"])

        visited_xml: set[str] = set()
        while queue:
            xml_path, owner = queue.pop(0)
            if xml_path in visited_xml:
                continue
            visited_xml.add(xml_path)
            try:
                config = ET.fromstring(source.read(xml_path))
            except (ET.ParseError, ValueError) as exc:
                unresolved.append({"owner": owner, "parameter": "xmlDependency", "value": xml_path,
                                   "status": f"invalid_xml:{exc}"})
                continue
            config_dir = str(PurePosixPath(xml_path).parent)
            config_bases = (config_dir, input_root, entry_dir, case_root, "Examples")
            for node in config.iter("Parameter"):
                name = node.get("name", "")
                value = (node.text or "").strip()
                if _is_file_parameter(name, value) and not _is_output_parameter(name, value):
                    add_reference(name, value, bases_for_value=config_bases, owner=xml_path)

        closure.setdefault(entry, set()).add("ORE entrypoint")
        dependencies = []
        for path, roles in sorted(closure.items()):
            blob = source.read(path)
            dependencies.append({"path": path, "sha256": hashlib.sha256(blob).hexdigest(),
                                 "roles": sorted(roles), "bytes": len(blob)})

        portfolio_path = None
        for ref in references:
            if ref["parameter"].lower() == "portfoliofile" and ref.get("path"):
                portfolio_path = ref["path"]
                break
        portfolio_root = None
        if portfolio_path:
            try:
                portfolio_root = ET.fromstring(source.read(portfolio_path))
            except ET.ParseError:
                pass
        portfolio = _portfolio_summary(portfolio_root)
        all_product_tokens = " ".join(portfolio["trade_types"]).lower()
        rate_products = sorted(p for p in portfolio["trade_types"]
                               if p.casefold().replace("_", "") in RATE_PRODUCTS)
        fx_products = sorted(p for p in portfolio["trade_types"]
                             if p.casefold().replace("_", "") in FX_PRODUCTS)
        is_curve_building = PurePosixPath(entry).parts[1:2] == ("CurveBuilding",)
        rates_member = bool(rate_products or is_curve_building)
        fx_member = bool(fx_products or re.search(r"fxforward|fxoption|fxswap|fxspot", all_product_tokens))

        sensitivity_analytic = next((item for item in active if item["type"] == "sensitivity"), None)
        sensitivity_paths = sorted({ref["path"] for ref in references
                                    if ref.get("path") and
                                    ("sensitivity" in ref["parameter"].lower()
                                     or PurePosixPath(ref["path"]).name.lower().startswith("sensitivity"))})
        if sensitivity_analytic:
            for config_path in sensitivity_paths:
                try:
                    config_root = ET.fromstring(source.read(config_path))
                    sensitivity_configs.setdefault(config_path,
                                                   _sensitivity_config_detail(config_root, config_path))
                except ET.ParseError as exc:
                    sensitivity_configs.setdefault(config_path, {"path": config_path,
                                                                  "parse_error": str(exc)})
            sens_params = sensitivity_analytic["parameters"]
            sensitivity_report_files = [
                {"parameter": key, "file": value}
                for key, value in sorted(sens_params.items())
                if _is_report_file_parameter(key, value)
            ]
            config_details = [sensitivity_configs[path] for path in sensitivity_paths
                              if path in sensitivity_configs]
            risk_categories = sorted({category for detail in config_details
                                      for category in detail.get("risk_factor_categories", [])})
            risk_axes = {axis: ("DECLARED" if any(
                detail.get("par_zero_quote_risk", {}).get(axis) == "DECLARED"
                for detail in config_details) else "NOT_DECLARED")
                         for axis in ("par", "zero", "quote")}
            delta_gamma_parameters = {key: value for key, value in sens_params.items()
                                      if re.search(r"delta|gamma|cross", key, re.I)}
            delta_gamma_config = [field for detail in config_details
                                  for field in detail.get("scheme_delta_gamma_fields", [])
                                  if re.search(r"delta|gamma|cross", field.get("tag", ""), re.I)]
            sensitivity_summary: dict[str, Any] = {
                "state": "ACTIVE",
                "ingot_sensitivity_executable": False,
                "config_paths": sensitivity_paths,
                "analytic_parameters": sens_params,
                "risk_factor_categories": risk_categories,
                "par_zero_quote_risk": risk_axes,
                "delta_gamma_cross_gamma": {
                    "analytic_parameters": delta_gamma_parameters or "NOT_DECLARED",
                    "config_fields": delta_gamma_config or "NOT_DECLARED",
                },
                "bump_schemes": [field for detail in config_details
                                 for field in detail.get("scheme_delta_gamma_fields", [])
                                 if "scheme" in field.get("tag", "").lower()],
                "report_files": sensitivity_report_files,
                "report_keys": "NOT_IN_INPUT_XML; actual report schema/keys required for acceptance",
            }
        else:
            sensitivity_summary = {"state": "N/A", "ingot_sensitivity_executable": None,
                                   "config_paths": [], "analytic_parameters": {},
                                   "report_files": [], "report_keys": "N/A"}

        known_analytics = sorted(set(active_types) & SUPPORTED_FAST_ANALYTICS)
        unsupported_analytics = sorted(set(active_types) - SUPPORTED_FAST_ANALYTICS)
        requested_scope = ("PRICING_ONLY" if active_types and not unsupported_analytics
                           else "FULL_REQUESTED_ANALYTICS")
        xml_closure = []
        for dependency in dependencies:
            if dependency["path"].lower().endswith(".xml"):
                try:
                    parsed = ET.fromstring(source.read(dependency["path"]))
                    xml_closure.append((dependency["path"], parsed))
                except ET.ParseError:
                    pass
        term_records = [record for path, xml in xml_closure
                        for record in _term_records(xml, path, _TERM_RE)]
        secondary_records = [record for path, xml in xml_closure
                             for record in _term_records(xml, path, _SECONDARY_RE, limit=80)]
        exercise_records = [item for item in term_records
                            if re.search(r"exercise|bermudan|penalty|fee", item["tag"], re.I)
                            or any(re.search(r"exercise|bermudan|penalty|fee", k + v, re.I)
                                   for k, v in item.get("attributes", {}).items())]
        csa_mpor_records = [item for item in term_records
                            if re.search(r"csa|collateral|mpor", item["tag"], re.I)
                            or any(re.search(r"csa|collateral|mpor", k + v, re.I)
                                   for k, v in item.get("attributes", {}).items())]
        model_records = [item for item in term_records
                         if re.search(r"model", item["tag"], re.I)
                         or any(re.search(r"model", k + v, re.I)
                                for k, v in item.get("attributes", {}).items())]
        swaption_case = any("swaption" in kind.casefold() or "callable" in kind.casefold()
                            for kind in portfolio["trade_types"])
        partial_exercise_terms = [item for item in exercise_records
                                  if re.search(r"partial.?exercise", item["tag"], re.I)
                                  or any(re.search(r"partial.?exercise", k + v, re.I)
                                         for k, v in item.get("attributes", {}).items())]
        explicit_bermudan_terms = [item for item in exercise_records
                                   if any(re.search(r"bermudan", value, re.I)
                                          for value in [item["tag"], item.get("text", ""),
                                                        *item.get("attributes", {}).keys(),
                                                        *item.get("attributes", {}).values()])]
        exercise_schedule_terms = [item for item in exercise_records
                                   if re.search(r"exercise(date|dates|schedule)", item["tag"], re.I)]
        penalty_fee_terms = [item for item in exercise_records
                             if _is_exercise_penalty_or_fee(item)]
        if swaption_case:
            bermudan_coverage: dict[str, Any] = {
                "state": "INVENTORY_ONLY; IMPLEMENTATION_DEFERRED",
                "swaption_product_present": True,
                "bermudan_style": "EXPLICITLY_CONFIGURED" if explicit_bermudan_terms
                else "NOT_EXPLICIT_IN_SCANNED_RAW_TERMS",
                "partial_exercise": "CONFIGURED" if partial_exercise_terms
                else "NOT_DECLARED_IN_SCANNED_RAW_TERMS",
                "exercise_schedule": exercise_schedule_terms or "NO_EXPLICIT_EXERCISE_SCHEDULE_TERM_FOUND",
                "penalty_fee_terms": penalty_fee_terms or "NOT_DECLARED_IN_SCANNED_RAW_TERMS",
                "required_acceptance_cases": [
                    "Bermudan partial exercise",
                    "Bermudan nonstandard exercise schedule",
                    "Bermudan exercise penalties or fees",
                ],
                "evidence": {"bermudan": explicit_bermudan_terms,
                             "partial_exercise": partial_exercise_terms,
                             "penalty_fee": penalty_fee_terms},
            }
        else:
            bermudan_coverage = {"state": "N/A", "swaption_product_present": False}
        simulation_market = _simulation_market_nodes(xml_closure)
        curve_fixing_details = _curve_fixing_summary(source, dependencies)
        report_requirements = []
        for analytic in active:
            for name, value in sorted(analytic["parameters"].items()):
                if _is_report_file_parameter(name, value):
                    report_requirements.append({"analytic": analytic["type"],
                                               "parameter": name, "file": value,
                                               "key_contract": "UNDECLARED_UNTIL_REPORT_SCHEMA_IS_CAPTURED"})

        normalized = _normalize_xml_for_fingerprint(root)
        content_hashes = sorted(item["sha256"] for item in dependencies if item["path"] != entry)
        fingerprint_payload = json.dumps({"xml": normalized.decode("utf-8"),
                                          "dependencies": content_hashes},
                                         sort_keys=True, separators=(",", ":"))
        fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
        fingerprint_members[fingerprint].append(entry)

        record.update({
            "inventory_status": "INVENTORIED",
            "static_ingot_analytics_status": (
                "REQUESTS_ANALYTICS_OUTSIDE_PRICING_SLICE" if unsupported_analytics
                else "REQUESTS_PRICING_SLICE_ANALYTICS"
            ),
            "setup": {"asof_date": setup.get("asofDate"), "input_path": input_path,
                      "output_path": setup.get("outputPath"),
                      "imply_todays_fixings": setup.get("implyTodaysFixings")},
            "active_analytics": active,
            "requested_scope": requested_scope,
            "ingot_npv_support": "NOT_EXECUTED_IN_FULL_CORPUS",
            "ingot_supported_analytics": known_analytics,
            "ingot_unsupported_requested_analytics": unsupported_analytics,
            "ingot_sensitivity_executable": sensitivity_summary["ingot_sensitivity_executable"],
            "sensitivity": sensitivity_summary,
            "portfolio": portfolio,
            "rates_fx_subset": {"rates": rates_member, "fx": fx_member,
                                "rates_products": rate_products, "fx_products": fx_products},
            "curve_and_fixing_conventions": {
                "raw_config_paths": [item["path"] for item in dependencies
                                     if any(word in item["path"].lower() for word in
                                            ("curveconfig", "convention", "today", "market", "fixing"))],
                "referenced_input_paths": [ref for ref in references
                                           if any(word in ref["parameter"].lower() for word in
                                                  ("curve", "convention", "market", "fixing", "portfolio"))],
                **curve_fixing_details,
            },
            "model_terms": model_records[:240],
            "simulation_market_nodes": simulation_market or "N/A",
            "csa_mpor_terms": csa_mpor_records[:240],
            "exercise_penalty_fee_terms": exercise_records[:240],
            "bermudan_coverage": bermudan_coverage,
            "secondary_curve_terms": secondary_records[:120],
            "raw_dependency_closure": dependencies,
            "dependency_resolution": references,
            "unresolved_input_references": unresolved,
            "runtime_generated_intermediates_or_missing": runtime_artifacts,
            "dependency_closed": not unresolved,
            "declared_reports": report_requirements,
            "report_manifest_status": "NOT_RUN; complete outputs, headers, row counts and keys required for acceptance",
            "semantic_fingerprint_sha256": fingerprint,
        })
        records.append(record)

    for record in records:
        fp = record.get("semantic_fingerprint_sha256")
        if fp:
            members = fingerprint_members[fp]
            record["duplicate_configuration_count"] = len(members)
            record["duplicate_configuration_members"] = members

    rates_fx = [item for item in records if item.get("rates_fx_subset", {}).get("rates")
                or item.get("rates_fx_subset", {}).get("fx")]
    status_counts = Counter(item.get("inventory_status", "UNKNOWN") for item in records)
    static_ingot_counts = Counter(item.get("static_ingot_analytics_status", "UNKNOWN")
                                  for item in records)
    return {
        "schema_version": 1,
        "source": {"repository": "Open Source Risk Engine", "root": source.repo,
                   "commit": source.commit, "tree_path": "Examples",
                   "working_tree_read": False},
        "summary": {
            "entrypoint_count": len(records),
            "rates_fx_subset_count": len(rates_fx),
            "rates_only_count": sum(bool(x["rates_fx_subset"]["rates"] and not x["rates_fx_subset"]["fx"]) for x in rates_fx),
            "fx_only_count": sum(bool(x["rates_fx_subset"]["fx"] and not x["rates_fx_subset"]["rates"]) for x in rates_fx),
            "rates_and_fx_count": sum(bool(x["rates_fx_subset"]["rates"] and x["rates_fx_subset"]["fx"]) for x in rates_fx),
            "by_example": dict(sorted(example_counts.items())),
            "active_analytics_entrypoint_counts": dict(sorted(analytics_counts.items())),
            "active_sensitivity_entrypoint_count": sum(
                item.get("sensitivity", {}).get("state") == "ACTIVE" for item in records),
            "unique_sensitivity_config_count": len(sensitivity_configs),
            "distinct_configurations": len(fingerprint_members),
            "duplicate_entrypoints_after_configuration_dedup": len(records) - len(fingerprint_members),
            "entrypoint_inventory_status_counts": dict(sorted(status_counts.items())),
            "static_ingot_analytics_status_counts": dict(sorted(static_ingot_counts.items())),
            "dependency_closed_entrypoint_count": sum(item.get("dependency_closed", False)
                                                       for item in records),
            "entrypoints_with_unresolved_input_references": sum(
                bool(item.get("unresolved_input_references")) for item in records),
            "bounded_full_corpus_execution": False,
            "static_inventory_is_not_execution_evidence": True,
        },
        "sensitivity_configs": dict(sorted(sensitivity_configs.items())),
        "cases": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-root", default=DEFAULT_ORE_ROOT)
    parser.add_argument("--commit", default=ORE_COMMIT)
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    source = GitSource(args.ore_root, args.commit)
    report = build_inventory(source)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output == "-":
        print(encoded, end="")
    else:
        with open(args.output, "w", encoding="utf-8") as output:
            output.write(encoded)
    summary = report["summary"]
    print(json.dumps({"status": "PASS", "commit": source.commit,
                      "entrypoints": summary["entrypoint_count"],
                      "rates_fx_subset": summary["rates_fx_subset_count"],
                      "unique_configurations": summary["distinct_configurations"]},
                     sort_keys=True), file=__import__("sys").stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
