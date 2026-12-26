"""Internal planning and publication helpers for the ORE-compatible CLI."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version as _distribution_version
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

from ingot.adapters.ore_xml import bind_sensitivity_switches
from ingot.cli_publication_reservations import deferred_native_reserved_targets
from ingot.adapters.ore_run_validation import npv_additional_results_disabled

_VERSION = _distribution_version("ingot")
_MINIMAL_SETUP_CALIBRATION_OUTPUTS = (
    "todaysmarketcalibration.csv",
    "todaysmarketcalibration_cashflows.csv",
)
_MINIMAL_SETUP_SIMULATION_OUTPUTS = (
    "exposure_nettingset_CPTY_A.csv",
    "xva.csv",
    "ingot_compatibility_xva.json",
    "ingot_compatibility_cube.csv",
    "ingot_compatibility_exposure.csv",
)


def publish_resolved_report_route(dispatch, output_dir: Path):
    """Execute publication for either prepared source-bound report route."""
    status = getattr(dispatch.status, "value", dispatch.status)
    if status != "RESOLVED":
        raise ValueError("report publication requires a resolved capability")
    if dispatch.capability == "original_cli_reports":
        from ingot.adapters.original_cli_reports import publish_original_cli_reports

        return publish_original_cli_reports(dispatch.prepared_result, output_dir)
    if dispatch.capability == "curvebuilding_discount_ratio":
        from ingot.adapters.curvebuilding_discountratio_cli import run_discountratio_reports

        return run_discountratio_reports(dispatch.prepared_result, output_dir)
    raise ValueError(f"capability {dispatch.capability!r} has no prepared report publisher")


def _entrypoint_working_directory(
    ore_xml: Path, working_directory: Path | None,
) -> Path:
    """Resolve relative ORE paths consistently for direct and CLI calls.

    The ordinary CLI treats an entrypoint under an ``Input`` directory as a
    request rooted at that directory's parent. Keep the engine dispatcher on
    the same source-relative contract when callers omit an explicit base.
    """
    if working_directory is not None:
        return Path(working_directory).resolve()
    entrypoint = Path(ore_xml).resolve()
    if entrypoint.parent.name.casefold() == "input":
        return entrypoint.parent.parent
    return entrypoint.parent


def report_output_directory(ore_xml: Path, *, root: ET.Element | None = None) -> Path:
    if root is None:
        root = ET.parse(Path(ore_xml)).getroot()
    setups = root.findall("./Setup")
    if len(setups) != 1:
        raise ValueError("one ORE Setup block is required for output publication")
    values = setups[0].findall("./Parameter[@name='outputPath']")
    if len(values) > 1:
        raise ValueError("Setup outputPath is ambiguous")
    configured = Path((values[0].text or "Output").strip() if values else "Output")
    case_root = _entrypoint_working_directory(Path(ore_xml), None)
    output_dir = (configured if configured.is_absolute() else case_root / configured).resolve()
    if not output_dir.is_relative_to(case_root):
        raise ValueError("outputPath must stay within the ORE case directory")
    return output_dir


@dataclass(frozen=True, slots=True)
class CliPublicationPlan:
    """Complete, validated destination set for one ordinary CLI run."""

    output_dir: Path
    log_path: Path
    report_paths: tuple[Path, ...]
    report_names: tuple[str, ...]


def _case_root(ore_xml: Path) -> Path:
    resolved = Path(ore_xml).resolve()
    base = resolved.parent.parent if resolved.parent.name.lower() == "input" else resolved.parent
    return base.resolve()


def _parameter_values(parent: ET.Element, label: str) -> dict[str, str]:
    if any(child.tag != "Parameter" for child in parent):
        raise ValueError(f"cannot safely plan unrecognized {label} output configuration")
    values: dict[str, str] = {}
    for node in parent.findall("./Parameter"):
        name = node.get("name")
        if (not name or name in values or node.attrib != {"name": name}
                or list(node)):
            raise ValueError(f"cannot safely plan malformed {label} parameters")
        values[name] = (node.text or "").strip()
    return bind_sensitivity_switches(parent, values)


def _minimal_setup_report_names(request) -> tuple[str, ...]:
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
        names.extend(_MINIMAL_SETUP_CALIBRATION_OUTPUTS)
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
        names.extend((
            simulation.get("cubeFile", ""),
            simulation.get("aggregationScenarioDataFileName", ""),
            xva.get("rawCubeOutputFile", ""),
            xva.get("netCubeOutputFile", ""),
            *_MINIMAL_SETUP_SIMULATION_OUTPUTS[:1],
            f"exposure_trade_{trade_id}.csv",
            *_MINIMAL_SETUP_SIMULATION_OUTPUTS[1:],
        ))
    else:
        names.append("ingot_minimal_setup_manifest.json")
    return tuple(names)


def _ordinary_report_names(root: ET.Element, *, allow_past_cashflows: bool = False) -> tuple[str, ...]:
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
        params = _parameter_values(analytic, f"analytic {analytic.get('type')!r}")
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
        if kind == "npv" and "additionalResults" in params:
            # ORE defaults this switch to false. Explicit N is therefore an
            # inactive spelling of the same ordinary NPV request and produces
            # no additional-results artifact. Keep the active report request
            # unsupported here; it has separate pricing and publication needs.
            if not npv_additional_results_disabled(kind, params):
                raise ValueError("ordinary NPV reports support additionalResults='N' only")
            allowed.add("additionalResults")
        if kind == "cashflow" and allow_past_cashflows:
            allowed.add("includePastCashflows")
        if set(params) - allowed:
            raise ValueError(f"cannot safely plan unrepresented active {kind} parameters")
        if kind == "cashflow" and params.get("includePastCashflows", "N") not in (
                {"N", "Y"} if allow_past_cashflows else {"N"}):
            raise ValueError("cashflow includePastCashflows supports only 'N'"
                             + (" or 'Y' for the ordinary Swap report route"
                                if allow_past_cashflows else ""))
        filename = params.get("outputFileName", "")
        if not filename:
            raise ValueError(f"cannot determine outputFileName for active {kind} analytic")
        names.append(filename)
    if not names:
        raise ValueError("cannot plan ordinary outputs without an active report")
    return tuple(names)


def _plan_ordinary_publication(
    ore_xml: Path, dispatch, *, root: ET.Element | None = None,
    extra_report_names: tuple[str, ...] = (),
) -> CliPublicationPlan:
    """Resolve and validate ordinary report destinations before publication."""
    ore_xml = Path(ore_xml).resolve()
    if root is None:
        root = ET.parse(ore_xml).getroot()
    setup_blocks = root.findall("./Setup")
    if len(setup_blocks) != 1:
        raise ValueError("cannot safely plan ordinary outputs without one Setup block")
    logging_blocks = root.findall("./Logging")
    if len(logging_blocks) > 1:
        raise ValueError("cannot safely plan ordinary outputs with multiple Logging blocks")
    setup = _parameter_values(setup_blocks[0], "Setup")
    logging = _parameter_values(logging_blocks[0], "Logging") if logging_blocks else {}
    output_dir = report_output_directory(ore_xml, root=root)
    request = dispatch.request
    if request is not None and output_dir != request.output_root:
        raise ValueError("CLI output plan differs from the resolved MinimalSetup outputPath")

    if dispatch.capability == "original_cli_reports":
        report_names = dispatch.prepared_result.publication_names
    elif dispatch.capability == "curvebuilding_discount_ratio":
        from ingot.adapters.curvebuilding_discountratio_cli import available_report_contents

        if dispatch.prepared_result is None:
            raise ValueError("DiscountRatio dispatch did not prepare a source-bound result")
        report_names = tuple(
            filename for filename, _ in available_report_contents(dispatch.prepared_result)
        ) + ("ingot_original_report_manifest.json",)
    elif request is not None:
        report_names = _minimal_setup_report_names(request)
    else:
        report_names = _ordinary_report_names(
            root, allow_past_cashflows=_ordinary_swap_past_cashflow_scope(ore_xml, root))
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

    report_targets: list[Path] = []
    for filename in report_names:
        report_name = Path(filename)
        if (not filename or report_name.is_absolute() or ".." in report_name.parts
                or report_name.name != filename):
            raise ValueError(f"report destination must be a plain filename: {filename!r}")
        report_target = (output_dir / report_name).resolve()
        if not report_target.is_relative_to(output_dir):
            raise ValueError(f"report destination escapes outputPath: {filename!r}")
        report_targets.append(report_target)

    reserved_targets = deferred_native_reserved_targets(dispatch, output_dir)
    # Deferred native files still reserve their source-defined destinations.
    # Compare resolved paths alongside reports and the log before publication.
    all_targets = [*report_targets, log_target, *reserved_targets]
    canonical = [target.as_posix().casefold() for target in all_targets]
    if len(canonical) != len(set(canonical)):
        raise ValueError("planned output files collide")
    return CliPublicationPlan(output_dir, log_target, tuple(report_targets), report_names)


def _ordinary_swap_past_cashflow_scope(ore_xml: Path, root: ET.Element) -> bool:
    """Recognize only an ordinary all-Swap NPV/cashflow request for preflight."""
    try:
        from ingot.adapters.original_cli_source import _active_analytics, _portfolio_types

        analytics = set(_active_analytics(root))
        products = _portfolio_types(Path(ore_xml), root)
        return (bool(products) and set(products) == {"swap"}
                and "cashflow" in analytics and analytics <= {"npv", "cashflow"})
    except (OSError, ET.ParseError, ValueError):
        return False


def _write_cli_log(
    ore_xml: Path,
    *,
    status: str,
    message: str,
    configuration: CliPublicationPlan,
) -> None:
    """Publish a small, explicitly INGOT-specific log beside requested files."""
    output_dir, target = configuration.output_dir, configuration.log_path
    if target.is_symlink():
        raise ValueError(f"logFile must not be a symlink: {target}")
    resolved_target = target.resolve()
    if resolved_target != target or not resolved_target.is_relative_to(output_dir):
        raise ValueError("logFile path changed or escaped outputPath during the run")
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = (
        "INGOT run log",
        f"version: {_VERSION}",
        f"status: {status}",
        f"input: {ore_xml}",
        f"planned reports: {', '.join(configuration.report_names)}",
        f"message: {message}",
    )
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write("\n".join(lines) + "\n")
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)


def _missing_publications(configuration: CliPublicationPlan) -> tuple[str, ...]:
    """Return planned reports that did not reach their configured destination."""
    return tuple(
        name for name, path in zip(configuration.report_names, configuration.report_paths, strict=True)
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0
    )


