"""Publish MinimalSetup report files under the active ORE output names."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ingot.adapters.minimal_setup_request import MinimalSetupRequest


def write_minimal_setup_outputs(content: dict[str, str | bytes], output_dir: Path) -> None:
    """Atomically write a set of report artifacts into the requested directory."""
    if output_dir.is_symlink():
        raise ValueError("MinimalSetup outputPath must not be a symlink")
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        for name, value in content.items():
            target = output_dir / name
            fd, temporary = tempfile.mkstemp(
                prefix=f".{name}.", suffix=".tmp", dir=output_dir)
            temporary_path = Path(temporary)
            payload = value if isinstance(value, bytes) else value.encode("utf-8")
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
            staged.append((temporary_path, target))
        for temporary_path, target in staged:
            os.replace(temporary_path, target)
    finally:
        for temporary_path, _ in staged:
            temporary_path.unlink(missing_ok=True)


def rename_minimal_setup_outputs(
    content: dict[str, str | bytes], request: MinimalSetupRequest,
) -> None:
    """Apply configured Analytics filenames to internally rendered reports."""
    pairs = [
        ("npv.csv", request.analytics["npv"]["outputFileName"]),
        ("flows.csv", request.analytics["cashflow"]["outputFileName"]),
        ("curves.csv", request.analytics["curves"]["outputFileName"]),
    ]
    if request.simulation_active:
        simulation = request.analytics["simulation"]
        xva = request.analytics["xva"]
        pairs.extend((
            ("cube.csv.gz", simulation["cubeFile"]),
            ("scenariodata.csv.gz", simulation["aggregationScenarioDataFileName"]),
            ("rawcube.csv", xva["rawCubeOutputFile"]),
            ("netcube.csv", xva["netCubeOutputFile"]),
        ))
    for internal, requested in pairs:
        if internal in content and internal != requested:
            if requested in content:
                raise ValueError(f"requested output filename collides with {requested}")
            content[requested] = content.pop(internal)


__all__ = ["rename_minimal_setup_outputs", "write_minimal_setup_outputs"]
