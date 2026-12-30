"""Snapshot and validate ORE input lists before report publication."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths


def _snapshot_ordered_list_sources(ore_xml: Path, *, root: ET.Element | None = None,
                                   paths: OreRunPaths | None = None) -> tuple[tuple[Path, str], ...]:
    """Bind raw bytes for explicitly ordered portfolio, market and fixing lists."""
    from ingot.adapters.original_cli_source import has_multiple_portfolio_files
    from ingot.adapters.market_data_file_list import has_multiple_market_data_files
    from ingot.adapters.fixing_data_file_list import has_multiple_fixing_data_files

    entry = Path(ore_xml)
    if root is None:
        root = ET.parse(entry).getroot()
    if not (has_multiple_portfolio_files(entry, root)
            or has_multiple_market_data_files(entry, root)
            or has_multiple_fixing_data_files(entry, root)):
        return ()
    from ingot.adapters.ore_input import resolve_pricing_request
    request, _ = resolve_pricing_request(
        entry, root=root, paths=paths, allow_single_fixed=True, allow_past_cashflows=True)
    paths = tuple(dict.fromkeys((
        *(request.portfolio_sources.paths if request.portfolio_sources else ()),
        *(request.market_data_sources.paths if request.market_data_sources else ()),
        *(request.fixing_data_sources.paths if request.fixing_data_sources else ()),
    )))
    return tuple((path, sha256(path.read_bytes()).hexdigest()) for path in paths)


def _validate_ordered_list_sources(sources: tuple[tuple[Path, str], ...]) -> None:
    for path, expected in sources:
        if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"ordered input source changed before report publication: {path.name}")


