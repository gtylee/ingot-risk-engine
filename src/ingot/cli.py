"""Command line entry point for INGOT's ORE-file-compatible runner.

The positional invocation and process statuses follow the pinned ORE command
line. Report contents remain the responsibility of the report writers; this
module plans their destinations, writes an INGOT run log, and reports status.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_setup_overrides import reject_unsupported_setup_overrides
from ingot.adapters.ordered_source_integrity import (
    _snapshot_ordered_list_sources,
    _validate_ordered_list_sources,
)

from ingot.adapters.ore_cli_publication import (
    CliPublicationPlan, _case_root, _missing_publications, _minimal_setup_report_names,
    _ordinary_report_names, _ordinary_swap_past_cashflow_scope, _parameter_values,
    _plan_ordinary_publication, _write_cli_log, _VERSION,
)


_USAGE = "usage: ingot path/to/ore.xml"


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


def _ordinary_run(
    ore_xml: Path, *, scenario_backend: str = "numpy", working_directory: Path | None = None,
) -> int:
    from ingot.adapters.ordinary_calendar_dispatch import launch_if_needed

    try:
        root = ET.parse(ore_xml).getroot()
        paths = OreRunPaths.bind(ore_xml, root, working_directory=working_directory)
        paths.publication_directory()
        result = launch_if_needed(ore_xml, scenario_backend, root=root, paths=paths)
    except Exception as exc:
        return _error(str(exc))
    if result is not None:
        return result
    return _ordinary_run_inline(ore_xml, scenario_backend=scenario_backend, root=root, paths=paths)


def _ordinary_run_inline(
    ore_xml: Path, *, scenario_backend: str = "numpy", isolated_calendar: bool = False,
    root: ET.Element | None = None, paths: OreRunPaths | None = None,
) -> int:
    # A calendar-isolated request imports the pricing engine in its
    # worker. The launching process only needs the routing checks.
    from ingot.adapters.curve_config_override_route import allow_supported_curve_config_override
    from ingot.engine import (EngineCapabilityStatus, dispatch_ore_capability,
                              publish_resolved_report_route, run_ordinary_pricing)
    from ingot.domain import PricingResult
    from ingot.adapters.ore_swap_pricing import ConfiguredEurSwapPricingResult
    from ingot.cli_calibration import (
        calibration_output_names, calibration_partial_message,
        publish_staged_ordinary, stage_ordinary_cli_calibration,
    )

    try:
        if root is None:
            root = ET.parse(ore_xml).getroot()
        paths = paths or OreRunPaths.bind(ore_xml, root, working_directory=Path.cwd())
        paths.publication_directory()
        # Existing narrow Python adapters keep source-layout defaults when
        # called directly. The CLI passes a resolved binding for every lane
        # that owns path selection; other split routes fail before valuation.
        listed_sources = _snapshot_ordered_list_sources(Path(ore_xml), root=root, paths=paths)
        backend_options = {} if scenario_backend == "numpy" else {"scenario_backend": scenario_backend}
        dispatch = dispatch_ore_capability(
            ore_xml, working_directory=paths.launch_dir, root=root, paths=paths, **backend_options)
        _validate_ordered_list_sources(listed_sources)
        if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
            raise ValueError(dispatch.error or "invalid supported ORE request")
        if dispatch.status is EngineCapabilityStatus.RESOLVED:
            from ingot.adapters.ore_setup_overrides import reject_unowned_output_format
            reject_unsupported_setup_overrides(
                root, allow_curve_config_override=allow_supported_curve_config_override(
                    Path(ore_xml), root, paths=paths))
            reject_unowned_output_format(root, dispatch.capability)
        calibration_stage = stage_ordinary_cli_calibration(
            ore_xml, root, dispatch, isolated_calendar=isolated_calendar, paths=paths)
        configuration = _plan_ordinary_publication(
            ore_xml, dispatch, root=root, paths=paths,
            extra_report_names=calibration_output_names(calibration_stage))
        if dispatch.status is EngineCapabilityStatus.RESOLVED:
            if dispatch.capability in {"original_cli_reports", "curvebuilding_discount_ratio"}:
                _validate_ordered_list_sources(listed_sources)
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
                    print(f"INGOT core analytics priced; supplemental reports incomplete. "
                          f"{manifest.get('diagnostic', '')}. Output: {manifest.get('output_path', 'configured outputPath')}.")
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

        calendar_scope = nullcontext()
        if isolated_calendar:
            from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

            calendar_scope = _isolated_cli_calendar_worker()
        with calendar_scope:
            report_only_cashflows = []
            result = run_ordinary_pricing(ore_xml, root=root, paths=paths,
                                          publish_reports=calibration_stage is None,
                                          report_only_cashflows_out=report_only_cashflows)
        if calibration_stage is not None and not isinstance(
                result, (PricingResult, ConfiguredEurSwapPricingResult)):
            message = f"Planned reports were not published: {', '.join(configuration.report_names)}."
            _write_cli_log(ore_xml, status="incomplete", message=message,
                           configuration=configuration)
            return _error(message)
        publish_staged_ordinary(
            result, root, configuration.output_dir, calibration_stage,
            report_only_cashflows=tuple(report_only_cashflows))
        missing = _missing_publications(configuration)
        if missing:
            message = f"Planned reports were not published: {', '.join(missing)}."
            _write_cli_log(ore_xml, status="incomplete", message=message,
                           configuration=configuration)
            return _error(message)
        partial = calibration_stage is not None
        message = f"Priced {len(result.trades)} trade(s); wrote requested reports."
        if partial:
            message += " " + calibration_partial_message()
        _write_cli_log(ore_xml, status="partial" if partial else "complete", message=message,
                       configuration=configuration)
        print(f"INGOT {message}")
        return 0
    except Exception as exc:
        return _error(str(exc))


def _compatibility_run(tokens: list[str], *, working_directory: Path | None = None) -> int:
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
            reject_unsupported_setup_overrides(ET.parse(args.ore_xml).getroot())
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
        return _ordinary_run(args.ore_xml, working_directory=working_directory)
    except Exception as exc:
        return _error(str(exc))


def main(argv: list[str] | None = None) -> int:
    """Run one ORE XML request and return an ORE-compatible shell status.

    A process invocation uses its launch directory. Passing an explicit
    argument vector from Python retains the path-only reader convention.
    """
    working_directory = Path.cwd() if argv is None else None
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens in (["-v"], ["--version"]):
        print(f"INGOT version {_VERSION}")
        return 0
    if tokens in (["-h"], ["--hash"]):
        print("INGOT source hash unavailable (not embedded in this Python build)")
        return 0
    if any(token == "--minimal-setup-compatibility" for token in tokens):
        return _compatibility_run(tokens, working_directory=working_directory)
    if tokens and any(token in ("--pinned-input", "--diagnostic-output") for token in tokens):
        return _compatibility_run(tokens, working_directory=working_directory)
    if "--scenario-backend" in tokens:
        parser = _IngotArgumentParser(prog="ingot", add_help=False, allow_abbrev=False)
        parser.add_argument("ore_xml", type=Path)
        parser.add_argument("--scenario-backend", choices=("numpy", "torch-cpu"), required=True)
        try:
            args = parser.parse_args(tokens)
            return _ordinary_run(args.ore_xml, scenario_backend=args.scenario_backend,
                                 working_directory=working_directory)
        except ValueError as exc:
            return _error(str(exc))
    if len(tokens) != 1:
        return _usage_error()
    return _ordinary_run(Path(tokens[0]), working_directory=working_directory)


if __name__ == "__main__":
    raise SystemExit(main())
