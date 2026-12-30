"""Shared ORE output path validation."""
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths, source_case_directory


def _entrypoint_working_directory(ore_xml: Path, working_directory: Path | None) -> Path:
    return (source_case_directory(ore_xml) if working_directory is None
            else Path(working_directory).resolve())


def report_output_directory(
    ore_xml: Path, *, root: ET.Element | None = None, paths: OreRunPaths | None = None,
) -> Path:
    if paths is None:
        if root is None:
            root = ET.parse(Path(ore_xml)).getroot()
        paths = OreRunPaths.bind(ore_xml, root)
    return paths.publication_directory()
