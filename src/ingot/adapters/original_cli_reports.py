from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.original_cli_source import (
    _case_root, _portfolio_root, _portfolio_types, _cross_currency_swap_portfolio, _active_analytics,
    configured_curvebuilding_scope, equity_mixed_xva_candidate, generic_linear_exposure_candidate,
    has_multiple_portfolio_files,
)
from ingot.adapters.report_inputs.curvebuilding_cli import build_curvebuilding_bundle
from ingot.errors import UnsupportedScenarioRuleError
from ingot.adapters.original_cli_completion import _artifact_row, core_analytics_complete, artifacts_complete
from ingot.adapters.original_cli_publisher import (
    MANIFEST_FILENAME, publish_original_cli_reports as _publish,
)

from ingot.reports.chunks import ReportChunks, ReportContent
from ingot.reports.publication import report_filename
from ingot.reports.ore_request import OreReportRequest



@dataclass(frozen=True, slots=True)
class OriginalCliReportBundle:
    capability: str
    entrypoint: Path
    source_sha256: str
    requested_analytics: tuple[str, ...]
    reports: Mapping[str, ReportContent]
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
                       or not isinstance(text, (str, bytes, ReportChunks)) for name, text in reports.items())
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
            "core_analytics_complete": self.core_analytics_complete,
            "error": self.error,
            "artifacts": [dict(row) for row in self.artifacts],
        }

    @property
    def publication_names(self) -> tuple[str, ...]:
        return (*self.reports, MANIFEST_FILENAME)

    @property
    def core_analytics_complete(self) -> bool:
        return core_analytics_complete(self.requested_analytics, self.artifacts)

    @property
    def diagnostic(self) -> str:
        if self.error:
            return self.error
        return "" if self.complete else (
            "one or more requested analytics are unsupported or partial; see "
            f"{MANIFEST_FILENAME}")


def select_original_cli_capability(ore_xml: str | Path, *, root: ET.Element | None = None) -> str | None:
    source = Path(ore_xml).resolve()
    try:
        if root is None:
            root = ET.parse(source).getroot()
        if root.tag != "ORE":
            return None
        if has_multiple_portfolio_files(source, root):
            return None
        analytics = set(_active_analytics(root))
        trade_types = _portfolio_types(source, root)
        product_kinds = set(trade_types)
    except (OSError, ET.ParseError, ValueError):
        return None
    from ingot.adapters.report_inputs.curvebuilding_fixed_float_ccs import (
        supports_fixed_float_ccs_report,
    )
    if supports_fixed_float_ccs_report(source, root, analytics, product_kinds):
        return "curvebuilding_fixed_float_ccs"
    if configured_curvebuilding_scope(source, root, analytics, product_kinds):
        return "curvebuilding_scoped_reports"
    if analytics == {"npv", "cashflow"} and product_kinds == {"swap"}:
        from ingot.adapters.report_inputs.market_risk_zero_coupon_cpi import is_zero_coupon_cpi_swap

        portfolio = _portfolio_root(source, root)
        trades = () if portfolio is None else tuple(portfolio.findall("./Trade"))
        if trades and all(is_zero_coupon_cpi_swap(trade) for trade in trades):
            return "zero_coupon_cpi_deterministic"
    equity = {"equityoption", "equityforward"}
    if product_kinds & equity and equity_mixed_xva_candidate(source, root, analytics):
        return "equity_mixed_xva"
    if product_kinds and product_kinds <= equity:
        return "equity_linear_deterministic"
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
    linear_lgm={"npv","simulation"}<=analytics and bool(analytics&{"xva","xvaSensitivity"})
    if (linear_lgm and product_kinds & {"swaption", "callableswap"}
            and product_kinds <= {"swap", "swaption", "callableswap"}):
        return "exposure_observation_exercise"
    if ("fxoption" in product_kinds and product_kinds.issubset({"fxoption", "fxforward"})
            and "npv" in analytics):
        return "exposure_linear_lgm_original" if linear_lgm else "exposure_fx_deterministic"
    if ("forwardrateagreement" in product_kinds
            and product_kinds <= {"forwardrateagreement", "swap"} and "npv" in analytics):
        return "exposure_linear_lgm_original" if linear_lgm else "exposure_fra_deterministic"
    if linear_lgm and generic_linear_exposure_candidate(product_kinds,source,root):
        return "exposure_linear_lgm_original"
    if product_kinds == {"capfloor"} and "npv" in analytics:
        if linear_lgm:
            return "exposure_linear_lgm_original"
        if analytics.intersection({"curves", "simulation", "xva"}):
            return "exposure_capfloor_deterministic"
        npv = next((item for item in root.findall("./Analytics/Analytic")
                    if item.get("type") == "npv"), None)
        additional_results = (
            (npv.findtext("./Parameter[@name='additionalResults']") or "N")
            if npv is not None else "N"
        )
        if npv is not None and additional_results.strip().upper() == "Y":
            return "exposure_capfloor_deterministic"
    return None


def _build_zero_coupon_cpi(source: Path) -> OriginalCliReportBundle:
    """Build the isolated deterministic NPV/flows-only ZeroCouponFixed/CPI request."""
    from ingot.adapters.report_inputs.market_risk_zero_coupon_cpi import (
        is_zero_coupon_cpi_swap, price_market_risk_ordinary_zero_coupon_cpi,
    )
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request
    from ingot.errors import UnsupportedInputError
    from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
    from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report

    root = ET.parse(source).getroot()
    request = read_ore_report_request(root)
    if set(request.active_by_name) != {"npv", "cashflow"}:
        raise UnsupportedInputError("zero-coupon CPI CLI route supports only NPV and cashflow analytics")
    portfolio = _portfolio_root(source, root)
    trades = () if portfolio is None else tuple(portfolio.findall("./Trade"))
    trade_ids = tuple(trade.get("id") or "" for trade in trades)
    if not trades or any(not is_zero_coupon_cpi_swap(trade) for trade in trades):
        raise UnsupportedInputError("zero-coupon CPI CLI route requires only supported redemption-pair trades")
    rows = price_market_risk_ordinary_zero_coupon_cpi(source, trade_ids=trade_ids)
    npv_request = request.active_by_name["npv"]
    flow_request = request.active_by_name["cashflow"]
    npv_file = npv_request.output_file("npv.csv")
    flow_file = flow_request.output_file("flows.csv")
    reports = {
        npv_file: render_ore_npv_report(
            sorted(rows.npv, key=lambda row: row.trade_id),
            number_format=OreNpvNumberFormat.SOURCE_FIXED),
        flow_file: render_ore_cashflow_report(
            sorted(rows.cashflows, key=lambda row: (row.trade_id, row.leg_no, row.cashflow_no)),
            number_format=OreCashflowNumberFormat.SOURCE_FIXED),
    }
    artifacts = tuple({
        "name": f"analytic_output:{analytic}/{filename}",
        "analytic": analytic, "requested": True, "status": "COMPLETE",
        "output_files": (filename,), "row_count": count, "blockers": (),
    } for analytic, filename, count in (
        ("npv", npv_file, len(rows.npv)), ("cashflow", flow_file, len(rows.cashflows))))
    return _bundle("zero_coupon_cpi_deterministic", source,
                   tuple(request.active_by_name), reports, True,
                   "selected discount and zero-inflation curves; one fixed/CPI redemption pair", artifacts)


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
    from .report_inputs.ore_request import read_npv_config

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
    config = read_npv_config(root)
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
        ore_file=source, source_files=files,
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


def _build_ccs(source: Path, *, scenario_backend: str = "numpy") -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_ccs_manifest import (
        build_original_exposure_ccs_cli_manifest,
    )

    manifest = build_original_exposure_ccs_cli_manifest(source, scenario_backend=scenario_backend)
    return _bundle("exposure_ccs_original", source, manifest.requested_analytics,
                   manifest.reports, manifest.requested_artifacts_complete,
                   manifest.scope, manifest.artifacts)



def _build_linear_lgm(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_linear_cli_artifacts import build_linear_cli_path_artifacts
    from ingot.adapters.report_inputs import source_calibration_publication as cal

    lane = "exposure_linear_lgm_original"
    root = ET.parse(source).getroot()
    kinds = set(_portfolio_types(source, root))
    if "fxoption" in kinds:
        ordinary = _build_fx(source, native_live=True)
    elif generic_linear_exposure_candidate(kinds,source,root):
        from ingot.adapters.report_inputs.exposure_heterogeneous_ordinary import build_heterogeneous_cli_bundle
        return build_heterogeneous_cli_bundle(source, lane, _bundle,
            xva_sensitivity_base="xvaSensitivity" in _active_analytics(root))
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
    return cal.attach_source_calibration_reports(_bundle(lane, source, ordinary.requested_analytics,
                   reports, artifacts_complete(artifacts),
                   ("active CSA CVA diagnostic"
                    if any(r["name"]=="active_csa_native_xva" for r in artifacts) else
                    "original raw FX/FRA/capfloor inactive-CSA static credit and named funding"),
                   artifacts))


def _build_observation_exercise(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.report_inputs.exposure_observation_exercise_cli import (
        build_observation_exercise_cli_artifacts,
    )
    reports, artifacts, requested = build_observation_exercise_cli_artifacts(source)
    return _bundle("exposure_observation_exercise", source, requested, reports,
                   artifacts_complete(artifacts),
                   "source-configured observation exercise and unilateral CVA, complete or explicitly scoped", artifacts)


def _build_mpor(source: Path) -> OriginalCliReportBundle:
    from ingot.adapters.scenario_inputs.ore_mpor_cli_artifacts import build_mpor_cli_artifacts

    reports, artifacts, requested = build_mpor_cli_artifacts(source, manifest_name=MANIFEST_FILENAME)
    capability = select_original_cli_capability(source)
    return _bundle(capability, source, requested, reports, artifacts_complete(artifacts),
                   "source-bound predecessor and native Symmetric collateral static XVA", artifacts)


def build_original_cli_reports(
    ore_xml: str | Path, capability: str, *, scenario_backend: str = "numpy",
    root: ET.Element | None = None, report_request: OreReportRequest | None = None,
) -> OriginalCliReportBundle:
    source = Path(ore_xml).resolve()
    from ingot.adapters.report_inputs.curvebuilding_fixed_float_ccs import (
        build_fixed_float_ccs_reports,
    )
    from ingot.adapters.report_inputs.equity_linear_cli import build_equity_linear_bundle
    from ingot.adapters.report_inputs.exposure_equity_xva_cli import build_equity_xva_bundle
    from ingot.adapters.report_inputs.market_risk_rates_only_cli import build_market_risk_bundle

    builders = {
        "zero_coupon_cpi_deterministic": _build_zero_coupon_cpi,
        "equity_mixed_xva": lambda path: build_equity_xva_bundle(path, _bundle),
        "equity_linear_deterministic": lambda path: build_equity_linear_bundle(path, _bundle),
        "exposure_fx_deterministic": _build_fx,
        "exposure_fra_deterministic": _build_fra,
        "exposure_capfloor_deterministic": _build_capfloor,
        "market_risk_sensitivity": lambda path: build_market_risk_bundle(path, _bundle, root, report_request),
        "exposure_ccs_original": _build_ccs,
        "exposure_linear_lgm_original": _build_linear_lgm,
        "exposure_observation_exercise": _build_observation_exercise,
        "exposure_mpor_producer": _build_mpor,
        "exposure_mpor_consumer": _build_mpor,
        "curvebuilding_scoped_reports": lambda path: build_curvebuilding_bundle(path, _bundle),
        "curvebuilding_fixed_float_ccs": lambda path: build_fixed_float_ccs_reports(path, _bundle),
    }
    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.report_inputs import (
        source_calibration_publication as cal, source_loader_snapshots as loader,
    )

    linear = capability == "exposure_linear_lgm_original"

    def failed(exc):
        failed_root = root if root is not None else ET.parse(source).getroot()
        return OriginalCliReportBundle(
            capability, source, sha256(source.read_bytes()).hexdigest(),
            _active_analytics(failed_root), {}, False,
            "bounded raw ORE report route; computation failed closed",
            (), str(exc),
        )

    def prepare():
        if scenario_backend == "numpy":
            bundle = builders[capability](source)
        elif scenario_backend == "torch-cpu" and capability == "exposure_ccs_original":
            bundle = _build_ccs(source, scenario_backend=scenario_backend)
        else:
            raise ValueError("optional CPU Torch source scenario pricing supports only configured CCS-containing swap portfolios")
        if capability.startswith("exposure_") and not linear:
            return cal.attach_source_calibration_reports(bundle)
        return bundle

    try:
        with exposure_calendar_preflight(source, capability):
            if not linear:
                return prepare()
            try:
                bundle = prepare()
            except Exception as exc:
                bundle = failed(exc)
            return loader.attach_source_loader_snapshots(bundle)
    except UnsupportedScenarioRuleError:
        raise
    except Exception as exc:
        return failed(exc)


def publish_original_cli_reports(
    bundle: OriginalCliReportBundle, output_dir: Path,
) -> dict[str, object]:
    """Publish the bundle."""
    return _publish(bundle, output_dir)


__all__ = [
    "MANIFEST_FILENAME", "OriginalCliReportBundle", "build_original_cli_reports",
    "publish_original_cli_reports", "select_original_cli_capability",
]
