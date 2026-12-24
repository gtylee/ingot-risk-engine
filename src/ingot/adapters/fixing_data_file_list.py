"""Ordered source binding for ORE fixingDataFile lists."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import os
import re
from xml.etree import ElementTree as ET

from ingot.domain.source_manifest import FixingDataFileManifest


def resolve_fixing_data_file_paths(configured: str, input_dir: Path) -> tuple[Path, ...]:
    """Resolve ordered fixing path names without opening their source bytes."""
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("fixingDataFile must name at least one fixing file")
    references = tuple(part.strip() for part in re.split(r"[,;]", configured))
    if any(not part for part in references):
        raise ValueError("fixingDataFile contains an empty file-list member")
    lexical_paths = tuple(Path(os.path.abspath(Path(part) if Path(part).is_absolute()
                                                else input_dir / part)) for part in references)
    # Canonicalize parent aliases (e.g. macOS /tmp -> /private/tmp) while
    # keeping the final component lexical so a configured symlink stays visible.
    return tuple(path.parent.resolve() / path.name for path in lexical_paths)


def read_fixing_data_file_list(configured: str, input_dir: Path) -> FixingDataFileManifest:
    paths = resolve_fixing_data_file_paths(configured, input_dir)
    if any(path.is_symlink() for path in paths):
        raise ValueError("fixing input must be a regular raw file")
    hashes = tuple(sha256(path.read_bytes()).hexdigest() for path in paths)
    return FixingDataFileManifest(paths, hashes)


def has_multiple_fixing_data_files(source: Path, root: ET.Element) -> bool:
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    input_dir = Path(values.get("inputPath") or "Input")
    if not input_dir.is_absolute():
        case_root = source.parent.parent if source.parent.name.casefold() == "input" else source.parent
        input_dir = case_root / input_dir
    configured = values.get("fixingDataFile", "")
    # Dispatch selection must not read source bytes; the selected route owns
    # the later source-bound parse and its missing-file diagnostic.
    return bool(configured and len(re.split(r"[,;]", configured)) > 1)
