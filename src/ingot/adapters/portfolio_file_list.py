"""Source-bound ordered portfolio file lists from the ORE Setup contract."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from ingot.adapters.ore_netting_identity import ore_netting_id
from ingot.domain.source_manifest import PortfolioFileManifest


def read_portfolio_file_list(configured: str, input_dir: Path) -> tuple[PortfolioFileManifest, ET.Element]:
    """Read all ORE comma/semicolon portfolio members in declared order.

    Each member is read once, hashed from those exact bytes, and parsed before
    returning. No later member is ignored after an earlier successful parse.
    Native ORE logs duplicate trade IDs and keeps the first occurrence; the
    manifest records each duplicate so callers can report it. A single member
    retains its original tree so callers keep legacy validation of all trades;
    the combined multi-member tree contains only the first occurrence.
    """
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("portfolioFile must name at least one portfolio XML file")
    references = tuple(part.strip() for part in re.split(r"[,;]", configured))
    if any(not part for part in references):
        raise ValueError("portfolioFile contains an empty file-list member")
    paths = tuple((Path(part) if Path(part).is_absolute() else input_dir / part).resolve()
                  for part in references)
    hashes: list[str] = []
    ids: list[str] = []
    duplicates: list[tuple[str, Path]] = []
    combined = ET.Element("Portfolio") if len(paths) > 1 else None
    for path in paths:
        raw = path.read_bytes()
        root = ET.fromstring(raw)
        if root.tag != "Portfolio":
            raise ValueError(f"portfolio source is not a <Portfolio> document: {path.name}")
        hashes.append(sha256(raw).hexdigest())
        for trade in root.findall("./Trade"):
            trade_id = trade.get("id") or ""
            if not trade_id:
                raise ValueError(f"portfolio trade in {path.name} has no id")
            if trade_id in ids:
                # ORE logs a structured trade error and keeps the first trade.
                # Retain the duplicate in the manifest so this is observable.
                duplicates.append((trade_id, path))
                continue
            ids.append(trade_id)
            envelope = trade.find("./Envelope")
            if envelope is not None and envelope.find("./NettingSetDetails") is not None:
                ore_netting_id(envelope)
            if combined is not None:
                combined.append(trade)
    manifest = PortfolioFileManifest(paths, tuple(hashes), tuple(ids), tuple(duplicates))
    return manifest, root if combined is None else combined
