"""Command line entry point for INGOT's ORE-file-compatible runner.

The positional invocation and process statuses follow the pinned ORE command
line. Report contents remain the responsibility of the report writers; this
module plans their destinations, writes an INGOT run log, and reports status.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version as _distribution_version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

from ingot.engine import (EngineCapabilityStatus, dispatch_ore_capability,
                          publish_resolved_report_route, report_output_directory, run)


_VERSION = _distribution_version("ingot")
_USAGE = "usage: ingot path/to/ore.xml"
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
    return values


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


def _ordinary_report_names(root: ET.Element) -> tuple[str, ...]:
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
        if set(params) - allowed:
            raise ValueError(f"cannot safely plan unrepresented active {kind} parameters")
        filename = params.get("outputFileName", "")
        if not filename:
            raise ValueError(f"cannot determine outputFileName for active {kind} analytic")
        names.append(filename)
    if not names:
        raise ValueError("cannot plan ordinary outputs without an active report")
    return tuple(names)


class _IngotArgumentParser(argparse.ArgumentParser):
    """Turn INGOT-only option errors into the native-style stdout failure."""

    def error(self, message: str) -> None:
        raise ValueError(message)


def _usage_error() -> int:
    sys.stdout.write(f"\n{_USAGE}\n\n")
    return 255


def _error(message: str) -> int:
    sys.stdout.write(f"\nan error occurred: {message}\n\n")
    return 255


def _plan_ordinary_publication(ore_xml: Path, dispatch) -> CliPublicationPlan:
    """Resolve and validate ordinary report destinations before publication."""
    ore_xml = Path(ore_xml).resolve()
    root = ET.parse(ore_xml).getroot()
    setup_blocks = root.findall("./Setup")
    if len(setup_blocks) != 1:
        raise ValueError("cannot safely plan ordinary outputs without one Setup block")
    logging_blocks = root.findall("./Logging")
    if len(logging_blocks) > 1:
        raise ValueError("cannot safely plan ordinary outputs with multiple Logging blocks")
    setup = _parameter_values(setup_blocks[0], "Setup")
    logging = _parameter_values(logging_blocks[0], "Logging") if logging_blocks else {}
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
        report_names = tuple(
            filename for filename, _ in available_report_contents(dispatch.prepared_result)
        ) + ("ingot_original_report_manifest.json",)
    elif request is not None:
        report_names = _minimal_setup_report_names(request)
    else:
        report_names = _ordinary_report_names(root)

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

    all_targets = [*report_targets, log_target]
    canonical = [target.as_posix().casefold() for target in all_targets]
    if len(canonical) != len(set(canonical)):
        raise ValueError("planned output files collide")
    return CliPublicationPlan(output_dir, log_target, tuple(report_targets), report_names)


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


def _ordinary_run(ore_xml: Path, *, scenario_backend: str = "numpy") -> int:
    try:
        root = ET.parse(ore_xml).getroot()
    except (OSError, ET.ParseError):
        return _ordinary_run_inline(ore_xml, scenario_backend=scenario_backend)
    if any((node.text or "").strip() for node in
           root.findall("./Setup/Parameter[@name='calendarAdjustment']")):
        from ingot.adapters.ore_swap_request import requires_fixing_aware_swap_contract

        # Only the fixing-aware deterministic EUR lane can apply a calendar
        # override in the worker. Other original lanes keep their own dispatch
        # and calendar preflight rather than being restarted speculatively.
        if not requires_fixing_aware_swap_contract(ore_xml):
            return _ordinary_run_inline(ore_xml, scenario_backend=scenario_backend)

        try:
            child = subprocess.run([
                sys.executable, "-m", "ingot._calendar_worker", str(ore_xml),
                "--scenario-backend", scenario_backend,
            ], check=False)
            return child.returncode
        except OSError as exc:
            return _error(f"could not start isolated calendar worker: {exc}")
    return _ordinary_run_inline(ore_xml, scenario_backend=scenario_backend)


def _ordinary_run_inline(
    ore_xml: Path, *, scenario_backend: str = "numpy", isolated_calendar: bool = False,
) -> int:
    try:
        backend_options = {} if scenario_backend == "numpy" else {"scenario_backend": scenario_backend}
        dispatch = dispatch_ore_capability(
            ore_xml, working_directory=_case_root(Path(ore_xml)), **backend_options)
        if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
            raise ValueError(dispatch.error or "invalid supported ORE request")
        configuration = _plan_ordinary_publication(ore_xml, dispatch)
        if dispatch.status is EngineCapabilityStatus.RESOLVED:
            if dispatch.capability in {"original_cli_reports", "curvebuilding_discount_ratio"}:
                manifest = publish_resolved_report_route(dispatch, configuration.output_dir)
                missing = _missing_publications(configuration)
                if missing:
                    message = f"Planned reports were not published: {', '.join(missing)}."
                    _write_cli_log(ore_xml, status="incomplete", message=message,
                                   configuration=configuration)
                    return _error(message)
                if manifest.get("ordinary_request_complete") is True:
                    message = "Computed all requested deterministic analytics."
                    _write_cli_log(ore_xml, status="complete", message=message,
                                   configuration=configuration)
                    print(f"INGOT priced requested deterministic analytics; wrote outputs to "
                          f"{manifest.get('output_path', 'configured outputPath')}.")
                    return 0
                core_complete = (dispatch.capability == "original_cli_reports"
                                 and manifest.get("core_analytics_complete") is True)
                message = f"Core analytics complete; supplemental reports remain incomplete ({manifest.get('diagnostic', '')})." if core_complete else f"Original request remains incomplete ({manifest.get('diagnostic', '')})."
                _write_cli_log(ore_xml, status="partial" if core_complete else "incomplete",
                               message=message, configuration=configuration)
                if core_complete:
                    print(f"INGOT core analytics priced; supplemental reports incomplete. Output: {manifest.get('output_path', 'configured outputPath')}.")
                    return 0
                return _error(f"INGOT published supported raw reports; {message}")

            from ingot.adapters.minimal_setup_original_cli import run_original_minimal_setup_cli

            manifest = run_original_minimal_setup_cli(ore_xml, request=dispatch.request)
            missing = _missing_publications(configuration)
            if missing:
                message = f"Planned reports were not published: {', '.join(missing)}."
                _write_cli_log(ore_xml, status="incomplete", message=message,
                               configuration=configuration)
                return _error(message)
            if manifest.get("ordinary_request_complete") is True:
                message = "Computed requested deterministic analytics."
                _write_cli_log(ore_xml, status="complete", message=message,
                               configuration=configuration)
                print(f"INGOT priced requested deterministic analytics; wrote outputs to "
                      f"{manifest.get('output_path', 'configured outputPath')}.")
                return 0
            blocked = ", ".join(name for name, _ in manifest["blocked_analytics"])
            unavailable = ", ".join(name for name, _ in manifest["unavailable_report_details"])
            remaining = "; ".join(value for value in (blocked, unavailable) if value)
            message = f"Original request remains incomplete ({remaining})."
            _write_cli_log(ore_xml, status="incomplete", message=message,
                           configuration=configuration)
            return _error(f"INGOT computed bounded diagnostics; {message}")

        if isolated_calendar:
            from ingot.adapters.ore_swap_request import (
                read_configured_eur_swap_request, requires_fixing_aware_swap_contract,
            )
            from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

            if requires_fixing_aware_swap_contract(ore_xml):
                # Validate the narrower deterministic route before permitting
                # any override. Other dispatch/publication paths stay guarded.
                request = read_configured_eur_swap_request(ore_xml)
                if request.calendar_adjustments:
                    with _isolated_cli_calendar_worker():
                        result = run(ore_xml)
                else:
                    result = run(ore_xml)
            else:
                result = run(ore_xml)
        else:
            result = run(ore_xml)
        missing = _missing_publications(configuration)
        if missing:
            message = f"Planned reports were not published: {', '.join(missing)}."
            _write_cli_log(ore_xml, status="incomplete", message=message,
                           configuration=configuration)
            return _error(message)
        message = f"Priced {len(result.trades)} trade(s); wrote requested reports."
        _write_cli_log(ore_xml, status="complete", message=message,
                       configuration=configuration)
        print(f"INGOT {message}")
        return 0
    except Exception as exc:
        return _error(str(exc))


def _compatibility_run(tokens: list[str]) -> int:
    parser = _IngotArgumentParser(
        prog="ingot", description="INGOT-specific MinimalSetup compatibility diagnostic",
        add_help=False, allow_abbrev=False)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument("--minimal-setup-compatibility", action="store_true")
    parser.add_argument("--pinned-input", type=Path)
    parser.add_argument("--diagnostic-output", type=Path)
    try:
        args = parser.parse_args(tokens)
        if args.minimal_setup_compatibility:
            if args.pinned_input is None or args.diagnostic_output is None:
                raise ValueError(
                    "compatibility mode requires --pinned-input and --diagnostic-output")
            from ingot.adapters.minimal_setup_compat_cli import (
                run_minimal_setup_compatibility_cli,
            )

            manifest = run_minimal_setup_compatibility_cli(
                args.ore_xml, args.pinned_input, args.diagnostic_output)
            print(f"INGOT computed {manifest['path_count']} MinimalSetup compatibility paths; "
                  "wrote labelled diagnostic reports.")
            return 0
        if args.pinned_input is not None or args.diagnostic_output is not None:
            raise ValueError("--pinned-input and --diagnostic-output require compatibility mode")
        return _ordinary_run(args.ore_xml)
    except Exception as exc:
        return _error(str(exc))


def main(argv: list[str] | None = None) -> int:
    """Run one ORE XML request and return an ORE-compatible shell status."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens in (["-v"], ["--version"]):
        print(f"INGOT version {_VERSION}")
        return 0
    if tokens in (["-h"], ["--hash"]):
        print("INGOT source hash unavailable (not embedded in this Python build)")
        return 0
    if any(token == "--minimal-setup-compatibility" for token in tokens):
        return _compatibility_run(tokens)
    if tokens and any(token in ("--pinned-input", "--diagnostic-output") for token in tokens):
        return _compatibility_run(tokens)
    if "--scenario-backend" in tokens:
        parser = _IngotArgumentParser(prog="ingot", add_help=False, allow_abbrev=False)
        parser.add_argument("ore_xml", type=Path)
        parser.add_argument("--scenario-backend", choices=("numpy", "torch-cpu"), required=True)
        try:
            args = parser.parse_args(tokens)
            return _ordinary_run(args.ore_xml, scenario_backend=args.scenario_backend)
        except ValueError as exc:
            return _error(str(exc))
    if len(tokens) != 1:
        return _usage_error()
    return _ordinary_run(Path(tokens[0]))


if __name__ == "__main__":
    raise SystemExit(main())
