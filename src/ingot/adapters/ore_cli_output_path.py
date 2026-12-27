"""Shared source-relative ORE output path resolution."""
from pathlib import Path
from xml.etree import ElementTree as ET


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
