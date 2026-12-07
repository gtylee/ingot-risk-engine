"""Command line entry point for INGOT's ORE-file-compatible runner.

The positional invocation and process statuses follow the pinned ORE command
line. Output reports remain the responsibility of the engine's report layer;
this module adds only an INGOT run log and command-level status text.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
from xml.etree import ElementTree as ET

from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability, run


_VERSION = "0.1.0"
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


def _cli_log_configuration(ore_xml: Path) -> tuple[Path, Path, tuple[str, ...]]:
    """Resolve log and active report destinations from the ORE case root."""
    ore_xml = Path(ore_xml).resolve()
    root = ET.parse(ore_xml).getroot()
    setup = {
        node.get("name"): (node.text or "").strip()
        for node in root.findall("./Setup/Parameter")
    }
    logging = {
        node.get("name"): (node.text or "").strip()
        for node in root.findall("./Logging/Parameter")
    }
    case_root = ore_xml.parent.parent if ore_xml.parent.name.lower() == "input" else ore_xml.parent
    case_root = case_root.resolve()
    configured_output = Path(setup.get("outputPath") or "Output")
    output_candidate = (configured_output if configured_output.is_absolute()
                        else case_root / configured_output)
    output_dir = output_candidate.resolve()
    if not output_dir.is_relative_to(case_root):
        raise ValueError("outputPath must stay within the ORE case directory")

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

    reports: list[str] = []
    report_targets: list[tuple[str, Path]] = []
    output_parameters = {"outputFileName", "cubeFile", "aggregationScenarioDataFileName"}
    for analytic in root.findall("./Analytics/Analytic"):
        params = {
            node.get("name"): (node.text or "").strip()
            for node in analytic.findall("./Parameter")
        }
        if params.get("active", "N").upper() != "Y":
            continue
        for parameter, filename in params.items():
            if parameter not in output_parameters and not parameter.endswith("OutputFile"):
                continue
            if not filename:
                continue
            reports.append(filename)
            report_name = Path(filename)
            report_candidate = (report_name if report_name.is_absolute()
                                else output_dir / report_name)
            report_targets.append((filename, report_candidate.resolve()))
    for filename, report_target in report_targets:
        if report_target.as_posix().casefold() == log_target.as_posix().casefold():
            raise ValueError(f"logFile collides with active report destination {filename!r}")
    return output_dir, log_target, tuple(reports)


def _write_cli_log(
    ore_xml: Path,
    *,
    status: str,
    message: str,
    configuration: tuple[Path, Path, tuple[str, ...]],
) -> None:
    """Publish a small, explicitly INGOT-specific log beside requested files."""
    output_dir, target, reports = configuration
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
        f"requested reports: {', '.join(reports) if reports else '(none declared)' }",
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


def _ordinary_run(ore_xml: Path) -> int:
    try:
        configuration = _cli_log_configuration(ore_xml)
        dispatch = dispatch_ore_capability(ore_xml)
        if dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED:
            raise ValueError(dispatch.error or "invalid supported ORE request")
        if dispatch.status is EngineCapabilityStatus.RESOLVED:
            from ingot.adapters.minimal_setup_original_cli import run_original_minimal_setup_cli

            manifest = run_original_minimal_setup_cli(ore_xml, request=dispatch.request)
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

        result = run(ore_xml)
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
    if len(tokens) != 1:
        return _usage_error()
    return _ordinary_run(Path(tokens[0]))


if __name__ == "__main__":
    raise SystemExit(main())
