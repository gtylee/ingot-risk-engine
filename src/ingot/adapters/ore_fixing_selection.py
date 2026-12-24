"""Bind and select raw fixing observations using the ORE CSVLoader policy."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.domain.fixings import FixingObservation, FixingSelection
from ingot.errors import UnsupportedInputError
from ingot.adapters.market_inputs.ore_loader_csv_snapshots import (
    read_fixing_snapshot, read_raw_loader_rows, source_day,
)
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file


_TRUE = {"Y", "YES", "TRUE", "True", "true", "1"}
_FALSE = {"N", "NO", "FALSE", "False", "false", "0"}


def _single_parameter(setup: ET.Element, name: str) -> str | None:
    nodes = setup.findall(f"./Parameter[@name='{name}']")
    if len(nodes) > 1 or any(node.attrib != {"name": name} or len(node) for node in nodes):
        raise UnsupportedInputError(f"ambiguous Setup {name} declaration")
    return (nodes[0].text or "").strip() if nodes else None


def fixing_controls_from_setup(setup: ET.Element) -> tuple[bool, date | None]:
    """Read CSVLoader controls; runtime ``fixingCutOffDate`` remains separate."""
    raw_imply = _single_parameter(setup, "implyTodaysFixings") or "N"
    if raw_imply in _TRUE:
        imply_today = True
    elif raw_imply in _FALSE:
        imply_today = False
    else:
        raise UnsupportedInputError(f"unrepresented implyTodaysFixings value {raw_imply!r}")
    return imply_today, fixing_cutoff_from_setup(setup)


def fixing_cutoff_from_setup(setup: ET.Element) -> date | None:
    """Read canonical CSVLoader cutoff without confusing runtime fixingCutOffDate."""
    raw_cutoff = _single_parameter(setup, "fixingCutoff")
    try:
        return source_day(raw_cutoff) if raw_cutoff else None
    except ValueError as exc:
        raise UnsupportedInputError(f"invalid Setup fixingCutoff: {exc}") from exc


def require_supported_ccs_fixing_cutoff(path: Path, capability: str) -> None:
    """Fail closed when CCS pricing would need an unrepresented loader cutoff."""
    if capability != "exposure_ccs_original":
        return
    root = ET.parse(path).getroot()
    setups = root.findall("Setup")
    if root.tag != "ORE" or len(setups) != 1:
        raise ValueError("fixingCutoff preflight requires one ORE Setup")
    nodes = setups[0].findall("./Parameter[@name='fixingCutoff']")
    if len(nodes) > 1 or any(node.attrib != {"name": "fixingCutoff"} or len(node) for node in nodes):
        raise ValueError("ambiguous Setup fixingCutoff declaration")
    if nodes and (nodes[0].text or "").strip():
        raise ValueError(
            "exposure_ccs_original cannot honor Setup fixingCutoff; "
            "financial valuation was refused before report construction")


def _from_bound_source(
    source: BoundSourceFile | None, *, asof: date | None,
    imply_today: bool | None, cutoff: date | None,
) -> FixingSelection:
    if source is None:
        return FixingSelection(asof, imply_today, cutoff, None, None, ())
    try:
        raw_rows = read_raw_loader_rows((source,))
        if any(not isfinite(row.value) for row in raw_rows):
            raise ValueError("fixing source contains a non-finite value")
        if asof is None:
            selected = {}
            for row in raw_rows:
                key = (row.name, row.date)
                if key in selected:
                    raise ValueError(f"duplicate fixing for {row.name} on {row.date}")
                selected[key] = row.value
            observations = tuple(FixingObservation(day, name, value)
                                 for (name, day), value in sorted(
                                     selected.items(), key=lambda item: (item[0][1], item[0][0])))
        else:
            if imply_today is None:
                raise ValueError("dated fixing selection requires implyTodaysFixings")
            selected_rows = read_fixing_snapshot(
                raw_rows, asof=asof, imply_today=imply_today, cutoff=cutoff)
            observations = tuple(FixingObservation(row.date, row.name, row.value)
                                 for row in selected_rows)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        detail = str(exc)
        if detail.startswith("duplicate fixing"):
            message = detail
        elif "non-finite" in detail:
            message = f"non-finite fixing: {detail}"
        else:
            message = f"invalid fixing record: {detail}"
        raise UnsupportedInputError(message) from exc
    return FixingSelection(asof, imply_today, cutoff, source.path, source.sha256, observations,
                           (source.path,), (source.sha256,))


def select_bound_fixing_sources(
    sources: tuple[BoundSourceFile, ...], *, asof: date,
    imply_today: bool, cutoff: date | None,
) -> FixingSelection:
    """Select ordered fixing files with native first-eligible-row semantics."""
    if not sources:
        return _from_bound_source(None, asof=asof, imply_today=imply_today, cutoff=cutoff)
    try:
        raw_rows = read_raw_loader_rows(sources)
        if any(not isfinite(row.value) for row in raw_rows):
            raise ValueError("fixing source contains a non-finite value")
        rows = read_fixing_snapshot(raw_rows, asof=asof,
                                    imply_today=imply_today, cutoff=cutoff)
        observations = tuple(FixingObservation(row.date, row.name, row.value) for row in rows)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        detail = str(exc)
        message = (detail if detail.startswith("duplicate fixing") else
                   f"non-finite fixing: {detail}" if "non-finite" in detail else
                   f"invalid fixing record: {detail}")
        raise UnsupportedInputError(message) from exc
    return FixingSelection(asof, imply_today, cutoff, sources[0].path, sources[0].sha256,
                           observations, tuple(item.path for item in sources),
                           tuple(item.sha256 for item in sources))


def select_fixing_source(
    path: Path | None, *, asof: date | None,
    imply_today: bool | None, cutoff: date | None,
) -> FixingSelection:
    """Select fixing observations and retain their source provenance.

    Dated ORE requests use CSVLoader first-observation semantics. Undated
    raw reads have no loader policy and reject duplicate records.
    """
    if path is None:
        return _from_bound_source(None, asof=asof, imply_today=imply_today, cutoff=cutoff)
    candidate = Path(path)
    if candidate.is_symlink():
        raise UnsupportedInputError("fixing input must be a regular raw file")
    if not candidate.exists():
        raise UnsupportedInputError(f"configured fixing input does not exist: {candidate}")
    if not candidate.is_file():
        raise UnsupportedInputError("fixing input must be a regular raw file")
    try:
        source = bind_source_file(candidate, "fixing input")
    except (OSError, ValueError) as exc:
        raise UnsupportedInputError(f"configured fixing input is unavailable: {exc}") from exc
    return _from_bound_source(source, asof=asof, imply_today=imply_today, cutoff=cutoff)


def select_bound_fixing_source(
    source: BoundSourceFile | None, *, asof: date,
    imply_today: bool, cutoff: date | None,
) -> FixingSelection:
    """Create the same typed selection from an already bound source file."""
    return _from_bound_source(source, asof=asof, imply_today=imply_today, cutoff=cutoff)


def applicable_fixings_for_index(
    selection: FixingSelection, index_name: str,
) -> dict[date, float]:
    """Project one selected raw index ID to its normalized applicable history."""
    if not isinstance(selection, FixingSelection) or not index_name:
        raise UnsupportedInputError("a bound fixing selection and index name are required")
    if not selection.source_is_unchanged():
        raise UnsupportedInputError("fixing source changed after request binding")
    result: dict[date, float] = {}
    for (raw_name, fixing_date), value in selection.fixings.items():
        if raw_name.upper() != index_name.upper():
            continue
        if fixing_date in result and result[fixing_date] != value:
            raise UnsupportedInputError(
                f"conflicting fixing aliases for {index_name} on {fixing_date}")
        result.setdefault(fixing_date, value)
    return result
