"""Bind a local CSA filename to the selected ORE Setup input directory."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_source import resolve_exposure_input_directory
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.errors import UnsupportedInputError


def bind_ore_csa_source(
    entrypoint: Path, root: ET.Element, filename: str | None, *,
    paths: OreRunPaths | None = None, label: str = "selected CSA source",
) -> BoundSourceFile:
    """Read the exact configured regular file; never fall back beside ore.xml."""
    if (not filename or filename in {".", ".."} or Path(filename).name != filename
            or "\\" in filename):
        raise UnsupportedInputError(f"{label} requires an explicit local CSA file")
    try:
        input_dir = resolve_exposure_input_directory(entrypoint, root, paths=paths)
        bound = bind_source_file(input_dir / filename, f"{label} under configured Setup inputPath")
    except ValueError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    if bound.path.parent != input_dir:
        raise UnsupportedInputError(f"{label} must resolve under configured Setup inputPath")
    return bound
