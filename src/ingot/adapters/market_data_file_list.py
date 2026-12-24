"""Ordered source binding for ORE marketDataFile lists."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

from ingot.domain.source_manifest import MarketDataFileManifest


def read_market_data_file_list(configured: str, input_dir: Path) -> MarketDataFileManifest:
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("marketDataFile must name at least one market-data file")
    references = tuple(part.strip() for part in re.split(r"[,;]", configured))
    if any(not part for part in references):
        raise ValueError("marketDataFile contains an empty file-list member")
    paths = tuple((Path(part) if Path(part).is_absolute() else input_dir / part).resolve()
                  for part in references)
    hashes = tuple(sha256(path.read_bytes()).hexdigest() for path in paths)
    return MarketDataFileManifest(paths, hashes)


def has_multiple_market_data_files(source: Path, root) -> bool:
    setup = root.find("./Setup")
    if setup is None:
        return False
    values = {node.get("name"): (node.text or "").strip()
              for node in setup.findall("./Parameter")}
    input_dir = Path(values.get("inputPath") or "Input")
    if not input_dir.is_absolute():
        case_root = source.parent.parent if source.parent.name.casefold() == "input" else source.parent
        input_dir = case_root / input_dir
    configured = values.get("marketDataFile", "")
    # Dispatch selection must not read source bytes; the selected route owns
    # the later source-bound parse and its missing-file diagnostic.
    return bool(configured and len(re.split(r"[,;]", configured)) > 1)
