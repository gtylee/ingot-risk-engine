"""Route supported original ORE report bundles to ordinary CLI publication."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.reports.publication import (
    publish_report_generation, render_generation_receipt, report_filename,
)


MANIFEST_FILENAME = "ingot_original_report_manifest.json"
_MANIFEST_SCHEMA = "ingot-original-cli-report-manifest-v2"
_LEGACY_SCHEMA = "ingot-original-cli-report-manifest-v1"


@dataclass(frozen=True, slots=True)
class OriginalCliReportBundle:
    """Computed files and explicit request coverage for one bounded CLI route."""

    capability: str
    entrypoint: Path
    source_sha256: str
    requested_analytics: tuple[str, ...]
    reports: Mapping[str, str | bytes]
    complete: bool
    scope: str
    artifacts: tuple[Mapping[str, object], ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        reports = dict(self.reports)
        canonical_names = tuple(name.casefold() for name in reports if isinstance(name, str))
        if (not self.capability or not self.scope or len(self.source_sha256) != 64
                or not self.entrypoint.is_absolute()
                or len(set(self.requested_analytics)) != len(self.requested_analytics)
                or len(canonical_names) != len(set(canonical_names))
                or any(not report_filename(name)
                       or name.casefold() == MANIFEST_FILENAME.casefold()
                       or not isinstance(text, (str, bytes)) for name, text in reports.items())
                or type(self.complete) is not bool):
            raise ValueError("original CLI report bundle has invalid identity or outputs")
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "requested_analytics", tuple(self.requested_analytics))
        object.__setattr__(self, "artifacts", tuple(MappingProxyType(dict(row))
                                                     for row in self.artifacts))

    @property
    def generation_metadata(self) -> Mapping[str, object]:
        return {
            "capability": self.capability,
            "scope": self.scope,
            "source_entrypoint": str(self.entrypoint),
            "source_entrypoint_sha256": self.source_sha256,
            "requested_analytics": self.requested_analytics,
            "complete": self.complete,
            "error": self.error,
            "artifacts": [dict(row) for row in self.artifacts],
        }

    @property
    def publication_names(self) -> tuple[str, ...]:
        return (*self.reports, MANIFEST_FILENAME)

    @property
    def publication_contents(self) -> Mapping[str, str | bytes]:
        contents = dict(self.reports)
        contents[MANIFEST_FILENAME] = render_generation_receipt(
            self.reports, manifest_name=MANIFEST_FILENAME, schema=_MANIFEST_SCHEMA,
            metadata=self.generation_metadata)
        return MappingProxyType(contents)

    @property
    def diagnostic(self) -> str:
        if self.error:
            return self.error
        return "" if self.complete else (
            "one or more requested analytics are unsupported or partial; see "
            f"{MANIFEST_FILENAME}")


def _case_root(source: Path) -> Path:
    return source.parent.parent if source.parent.name.casefold() == "input" else source.parent


def _active_analytics(root: ET.Element) -> tuple[str, ...]:
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    return tuple(read_ore_report_request(root).active_by_name)


def _portfolio_root(source: Path, root: ET.Element) -> ET.Element | None:
    setup = root.find("./Setup")
    if setup is None:
        return None
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    input_dir = Path(values.get("inputPath") or "Input")
    if not input_dir.is_absolute():
        input_dir = _case_root(source) / input_dir
    portfolio_name = values.get("portfolioFile", "")
    if not portfolio_name:
        return None
    portfolio = Path(portfolio_name)
    if not portfolio.is_absolute():
        portfolio = input_dir / portfolio
    portfolio_root = ET.parse(portfolio.resolve()).getroot()
    if portfolio_root.tag != "Portfolio":
        return None
    return portfolio_root


def _portfolio_types(source: Path, root: ET.Element) -> tuple[str, ...]:
    portfolio = _portfolio_root(source, root)
    if portfolio is None:
        return ()
    return tuple((node.findtext("./TradeType") or "").strip().casefold()
                 for node in portfolio.findall("./Trade"))


def _cross_currency_swap_portfolio(source: Path, root: ET.Element) -> bool:
    portfolio = _portfolio_root(source, root)
    return portfolio is not None and any(
        len({(leg.findtext("Currency") or "").strip().upper()
             for leg in trade.findall("./SwapData/LegData")}) > 1
        for trade in portfolio.findall("./Trade"))


def select_original_cli_capability(ore_xml: str | Path) -> str | None:
    """Select a bounded report adapter from active analytics and trade types."""
    source = Path(ore_xml).resolve()
    try:
        root = ET.parse(source).getroot()
        if root.tag != "ORE":
            return None
        analytics = set(_active_analytics(root))
        trade_types = _portfolio_types(source, root)
        product_kinds = set(trade_types)
    except (OSError, ET.ParseError, ValueError):
        return None
    if "sensitivity" in analytics:
        return "market_risk_sensitivity"
    if product_kinds == {"swap"} and "xva" in analytics and not _cross_currency_swap_portfolio(source, root):
        from ingot.adapters.scenario_inputs.ore_mpor_cli_source import select_mpor_cli_capability

        selected = select_mpor_cli_capability(source, root)
        if selected:
            return selected
    if (product_kinds == {"swap"} and {"npv", "simulation", "xva"} <= analytics
            and _cross_currency_swap_portfolio(source, root)):
        return "exposure_ccs_original"
    linear_lgm = {"npv", "simulation", "xva"} <= analytics
    if ("fxoption" in product_kinds and product_kinds.issubset({"fxoption", "fxforward"})
            and "npv" in analytics):
        return "exposure_linear_lgm_original" if linear_lgm else "exposure_fx_deterministic"
    if (trade_types.count("forwardrateagreement") == 1
            and product_kinds.issubset({"forwardrateagreement", "swap"})
            and len(trade_types) <= 4 and "npv" in analytics):
        return "exposure_linear_lgm_original" if linear_lgm else "exposure_fra_deterministic"
    if product_kinds == {"capfloor"} and "npv" in analytics:
        if linear_lgm:
            return "exposure_linear_lgm_original"
        if analytics.intersection({"curves", "simulation", "xva"}):
            return "exposure_capfloor_deterministic"
        root = ET.parse(source).getroot()
        npv = next((item for item in root.findall("./Analytics/Analytic")
                    if item.get("type") == "npv"), None)
        additional_results = (
            (npv.findtext("./Parameter[@name='additionalResults']") or "N")
            if npv is not None else "N"
        )
        if npv is not None and additional_results.strip().upper() == "Y":
            return "exposure_capfloor_deterministic"
    return None


def _artifact_row(item) -> dict[str, object]:
    if isinstance(item, Mapping):
        return dict(item)
    files = getattr(item, "output_files", ())
    output_file = getattr(item, "output_file", None)
    if output_file:
        files = (*files, output_file)
    return {
        "name": getattr(item, "name", getattr(item, "analytic", "artifact")),
        "analytic": getattr(item, "analytic", ""),
        "requested": bool(getattr(item, "requested", True)),
        "status": getattr(item, "status", "UNSUPPORTED"),
        "output_files": tuple(files),
        "row_count": getattr(item, "row_count", None),
        "blockers": tuple(getattr(item, "blockers", ())),
    }


def _bundle(capability: str, source: Path, requested: tuple[str, ...], reports,
            complete: bool, scope: str, artifacts=()) -> OriginalCliReportBundle:
    raw = source.read_bytes()
    return OriginalCliReportBundle(
        capability, source, sha256(raw).hexdigest(), requested, dict(reports),
        bool(complete), scope, tuple(_artifact_row(item) for item in artifacts),
    )


def _build_fx(source: Path, *, native_live: bool = False) -> OriginalCliReportBundle:
    from dataclasses import replace

    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs.exposure_fx_forward import (
        populate_exposure_fx_forward_additional_results,
    )
    from ingot.adapters.report_inputs.exposure_fx_manifest import (
        build_original_exposure_fx_deterministic_manifest,
    )
    from ingot.adapters.report_inputs.exposure_fx_option import (
        populate_exposure_fx_option_additional_results,
    )
    from ingot.adapters.report_inputs.exposure_fx_source import _validate_source_portfolio
    from ingot.domain import RunRequest, ValuationContext
    from ingot.ore_definitions.npv import parse_npv_report_config

    root = ET.parse(source).getroot()
    portfolio_path = Path(next(
        (node.text or "").strip() for node in root.findall("./Setup/Parameter")
        if node.get("name") == "portfolioFile"))
    input_path = Path(next(
        (node.text or "Input").strip() for node in root.findall("./Setup/Parameter")
        if node.get("name") == "inputPath"))
    if not input_path.is_absolute():
        input_path = _case_root(source) / input_path
    if not portfolio_path.is_absolute():
        portfolio_path = input_path / portfolio_path
    portfolio = ET.parse(portfolio_path.resolve()).getroot()
    forward_ids = tuple(
        (trade.get("id") or "").strip() for trade in portfolio.findall("./Trade")
        if (trade.findtext("./TradeType") or "").strip().casefold() == "fxforward")
    if not forward_ids or any(not item for item in forward_ids):
        raise ValueError("FX report request has no identifiable forward trades")
    assembly = assemble_exposure_market(source)
    config = parse_npv_report_config(root)
    files = assembly.source_files
    request = RunRequest(
        ValuationContext(assembly.asof, config.base_currency), (), source.parent,
        source.parent / "__reports_not_written__", files["marketDataFile"],
        files["fixingDataFile"], files["curveConfigFile"], files["conventionsFile"],
        files["marketConfigFile"],
        assembly.roles["pricing"].selector.requested_configuration,
        {"npv": config.resolved_output_file_name},
        imply_todays_fixings=(root.findtext(
            "./Setup/Parameter[@name='implyTodaysFixings']", "N",
        ) == "Y"),
    )
    source_forwards, _ = _validate_source_portfolio(request)
    if set(forward_ids) != set(source_forwards):
        raise ValueError("raw FX forward product set differs from the source-bound report builder")
    forwards = populate_exposure_fx_forward_additional_results(
        replace(request, portfolio=tuple(source_forwards.values())), assembly=assembly)
    options = populate_exposure_fx_option_additional_results(
        replace(request, portfolio=()), assembly=assembly)
    manifest = build_original_exposure_fx_deterministic_manifest(
        source, assembly=assembly, forward_population=forwards,
        option_population=options)
    if native_live:
        from ingot.adapters.report_inputs.exposure_fx_native_ordinary import build_native_fx_ordinary_reports

        reports, flows, live = build_native_fx_ordinary_reports(
            manifest, config, request, forwards.market, files["pricingEnginesFile"])
        artifacts = [_artifact_row(item) for item in manifest.artifacts]
        for row in artifacts:
            if row["name"] == "npv":
                row["row_count"] = len(live)
            elif row["name"] == "additional_results" and row["requested"]:
                row["row_count"] = len(reports["additional_results.csv"].splitlines()) - 1
            elif row["analytic"] == "cashflow" and row["requested"]:
                filename, = row["output_files"]
                reports[filename] = flows
                row.update(status="COMPLETE", blockers=(),
                           row_count=len(flows.splitlines())-1)
        return _bundle("exposure_fx_deterministic", source,
                       manifest.requested_analytics, reports, False,
                       "native-live original FX ordinary reports", artifacts)
    return _bundle("exposure_fx_deterministic", source,
                   manifest.requested_analytics, manifest.reports,
                   manifest.requested_artifacts_complete, manifest.scope,
                   manifest.artifacts)


def _build_fra(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_fra_manifest import (
        build_original_exposure_fra_deterministic_manifest,
    )
    from ingot.adapters.report_inputs.exposure_fra_reports import (
        render_original_exposure_fra_reports,
    )

    report_bundle = render_original_exposure_fra_reports(source)
    manifest = build_original_exposure_fra_deterministic_manifest(
        source, report_bundle=report_bundle)
    return _bundle("exposure_fra_deterministic", source,
                   manifest.requested_analytics, manifest.reports,
                   manifest.requested_artifacts_complete, manifest.scope,
                   manifest.artifacts)


def _build_capfloor(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_capfloor_reports import (
        build_exposure_capfloor_deterministic_reports,
    )

    manifest = build_exposure_capfloor_deterministic_reports(source)
    return _bundle("exposure_capfloor_deterministic", source,
                   manifest.requested_analytics, manifest.reports,
                   manifest.requested_artifacts_complete, manifest.scope,
                   manifest.artifacts)


def _build_ccs(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_ccs_manifest import (
        build_original_exposure_ccs_cli_manifest,
    )

    manifest = build_original_exposure_ccs_cli_manifest(source)
    return _bundle("exposure_ccs_original", source, manifest.requested_analytics,
                   manifest.reports, manifest.requested_artifacts_complete,
                   manifest.scope, manifest.artifacts)



def _build_linear_lgm(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts

    kinds = set(_portfolio_types(source, ET.parse(source).getroot()))
    if "fxoption" in kinds:
        ordinary = _build_fx(source, native_live=True)
    elif kinds == {"capfloor"}:
        ordinary = _build_capfloor(source)
    elif "forwardrateagreement" in kinds:
        ordinary = _build_fra(source)
    else:
        raise ValueError("unsupported original linear LGM product set")
    reports = dict(ordinary.reports)
    artifacts = [dict(row) for row in ordinary.artifacts
                 if row["analytic"] not in {"simulation", "xva"}]
    try:
        computed, path_artifacts = build_linear_cli_path_artifacts(source)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        for analytic in ("simulation", "xva"):
            artifacts.append({"name": analytic, "analytic": analytic,
                "requested": True, "status": "UNSUPPORTED",
                "output_files": (), "row_count": None, "blockers": (str(exc),)})
    else:
        if set(reports) & set(computed):
            raise ValueError("native linear and ordinary report filenames collide")
        reports.update(computed)
        artifacts.extend(path_artifacts)
    complete = all(row["status"] == "COMPLETE" for row in artifacts if row["requested"])
    return _bundle("exposure_linear_lgm_original", source, ordinary.requested_analytics,
                   reports, complete,
                   "original raw FX/FRA/capfloor inactive-CSA static credit and named funding",
                   artifacts)

def _build_market_risk(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.market_risk_sensitivity import (
        build_market_risk_sensitivity_report,
    )
    from ingot.adapters.risk_inputs.market_risk_scope import reprice_market_risk_node_scope
    from ingot.reports.market_risk_sensitivity import render_market_risk_sensitivity_report

    valuation = reprice_market_risk_node_scope(source)
    report = build_market_risk_sensitivity_report(valuation)
    artifacts = render_market_risk_sensitivity_report(report)
    coverage = tuple({
        "name": f"{row.category}:{row.identifier}",
        "analytic": row.category,
        "requested": True,
        "status": row.status.upper(),
        "output_files": (),
        "row_count": None,
        "blockers": (row.detail,) if row.status not in {"computed", "applied"} else (),
    } for row in report.coverage)
    active = valuation.scope.active_analytics
    fully_covered = all(row.status == "computed" for row in report.coverage
                        if row.category == "analytic")
    return _bundle("market_risk_sensitivity", source, active, artifacts.files,
                   fully_covered, valuation.scope.scope_description, coverage)


def _build_mpor(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.scenario_inputs.ore_mpor_cli_artifacts import build_mpor_cli_artifacts

    reports, artifacts, requested = build_mpor_cli_artifacts(source, manifest_name=MANIFEST_FILENAME)
    capability = select_original_cli_capability(source)
    complete = all(row["status"] == "COMPLETE" for row in artifacts if row["requested"])
    return _bundle(capability, source, requested, reports, complete,
                   "source-bound predecessor and native Symmetric collateral static XVA", artifacts)


def build_original_cli_reports(
    ore_xml: str | Path, capability: str,
) -> OriginalCliReportBundle:
    """Build existing typed report bundles selected from raw ORE capabilities."""
    source = Path(ore_xml).resolve()
    builders = {
        "exposure_fx_deterministic": _build_fx,
        "exposure_fra_deterministic": _build_fra,
        "exposure_capfloor_deterministic": _build_capfloor,
        "market_risk_sensitivity": _build_market_risk,
        "exposure_ccs_original": _build_ccs,
        "exposure_linear_lgm_original": _build_linear_lgm,
        "exposure_mpor_producer": _build_mpor,
        "exposure_mpor_consumer": _build_mpor,
    }
    try:
        bundle = builders[capability](source)
        from ingot.adapters.report_inputs.source_calibration_publication import attach_source_calibration_reports

        return attach_source_calibration_reports(bundle) if capability.startswith("exposure_") else bundle
    except Exception as exc:
        root = ET.parse(source).getroot()
        requested = _active_analytics(root)
        return OriginalCliReportBundle(
            capability, source, sha256(source.read_bytes()).hexdigest(),
            requested, {}, False,
            "bounded raw ORE report route; computation failed closed",
            (), str(exc),
        )


def publish_original_cli_reports(
    bundle: OriginalCliReportBundle, output_dir: Path,
) -> dict[str, object]:
    """Publish the current generation and retire only its predecessors' owned files."""
    output_dir = Path(output_dir).resolve()
    names = publish_report_generation(
        bundle.reports, output_dir, manifest_name=MANIFEST_FILENAME,
        schema=_MANIFEST_SCHEMA, legacy_schema=_LEGACY_SCHEMA,
        metadata=bundle.generation_metadata)
    return {
        "ordinary_request_complete": bundle.complete,
        "published_report_names": names,
        "output_path": str(output_dir),
        "diagnostic": bundle.diagnostic,
    }


__all__ = [
    "MANIFEST_FILENAME", "OriginalCliReportBundle", "build_original_cli_reports",
    "publish_original_cli_reports", "select_original_cli_capability",
]
