"""Attach ordinary ORE CSV loader snapshots without changing valuation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_loader_csv_snapshots import (
    read_dividend_snapshot, read_fixing_snapshot, read_market_snapshot, read_raw_loader_rows, source_day,
)
from ingot.adapters.market_inputs.ore_loader_market_demand import (
    build_loader_quote_selectors, read_loader_market_mappings, require_loader_curve_document,
)
from ingot.adapters.ore_equity_source_xml import source_boolean
from ingot.adapters.original_cli_source import _case_root
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.reports.ore_loader_snapshots import (
    DIVIDENDS_FILENAME, FIXINGS_FILENAME, MARKET_DATA_FILENAME,
    render_dividends, render_fixings, render_market_data,
)


_NAMES = (MARKET_DATA_FILENAME, FIXINGS_FILENAME, DIVIDENDS_FILENAME)
_ANALYTICS = frozenset({"npv", "cashflow", "curves", "simulation", "xva"})
_REQUIRED = frozenset({"npv", "simulation", "xva"})
_ERRORS = (ValueError, OSError, ET.ParseError)


@dataclass(frozen=True, slots=True)
class LoaderSnapshot:
    filename: str
    text: str
    rows: int
    sources: tuple[BoundSourceFile, ...]


def _setup(run: ET.Element) -> dict[str, str]:
    setups = run.findall("Setup")
    if run.tag != "ORE" or len(setups) != 1 or setups[0].attrib:
        raise ValueError("loader snapshot requires one ordinary ORE Setup")
    result: dict[str, str] = {}
    for node in setups[0]:
        key = node.get("name", "")
        if node.tag != "Parameter" or node.attrib.keys() != {"name"} or not key or len(node) or key in result:
            raise ValueError("ambiguous loader Setup field")
        result[key] = (node.text or "").strip()
    return result


def _inputs(
    input_dir: Path, setup: dict[str, str], key: str, *, singleton: bool = False, required: bool = False,
) -> tuple[BoundSourceFile, ...]:
    raw = setup.get(key, "")
    if not raw:
        if required:
            raise ValueError(f"loader snapshot requires {key}")
        return ()
    names = tuple(name.strip() for name in re.split("[,;]", raw))
    if not all(names) or (singleton and len(names) != 1):
        raise ValueError(f"ambiguous loader source list {key}")
    return tuple(bind_source_file(input_dir / name, f"loader {key}") for name in names)


def _loader_boolean(value: str, field: str) -> bool:
    # OREApp's loader uses the stand-alone parseBool map, not arbitrary
    # case-folded aliases (e.g. "YES" is valid but "yes" aborts).
    if value in {"Y", "YES", "TRUE", "True", "true", "1"}:
        return True
    if value in {"N", "NO", "FALSE", "False", "false", "0"}:
        return False
    raise ValueError(f"unrepresented ORE loader boolean {field}: {value!r}")


def _scope(run: ET.Element, setup: dict[str, str]) -> None:
    if any(setup.get(key, "") for key in ("marketDataLoaderInput", "marketDataLoaderOutput")):
        raise ValueError("binary ORE market data loader is unrepresented")
    # Legacy stand-alone ORE defaults. Do not infer library/alternate policy
    # snapshots from the native file inventory.
    if "allFixings" in setup and not source_boolean(setup["allFixings"], "allFixings"):
        raise ValueError("unrepresented loader policy allFixings")
    for key in ("eomInflationFixings", "useMarketDataFixings"):
        if (value := setup.get(key)) and _loader_boolean(value, key):
            raise ValueError(f"unrepresented loader policy {key}")
    if runtime_cutoff := setup.get("fixingCutOffDate"):
        # OREApp parses this setting at startup. Only the separate
        # fixingCutoff controls eligibility in the CSV loader below.
        try:
            source_day(runtime_cutoff)
        except ValueError as exc:
            raise ValueError(f"invalid or unrepresented runtime fixingCutOffDate: {runtime_cutoff!r}") from exc
    if setup.get("entireMarket"):
        # The stand-alone CSV loader filters the as-of quote inventory in
        # either retrieval or reporting; the rendered file has the same scope.
        _loader_boolean(setup["entireMarket"], "entireMarket")
    active = read_ore_report_request(run).active_by_name
    if not _REQUIRED <= active.keys() <= _ANALYTICS:
        raise ValueError("loader snapshots require bounded ordinary PRICING and XVA analytics")
    for item in active.values():
        for name in ("marketConfigFile", "curveConfigFile", "marketDataFile", "scenarioMarketDataFile"):
            if item.parameter(name, ""):
                raise ValueError(f"unrepresented distinct analytic loader source {name}")


def _require_empty_reference_data(sources: tuple[BoundSourceFile, ...]) -> None:
    if not sources:
        return
    document = ET.fromstring(sources[0].contents)
    if document.tag != "ReferenceData":
        raise ValueError("loader referenceDataFile requires a ReferenceData root")
    if document.attrib or len(document) or (document.text or "").strip():
        raise ValueError("nonempty reference data is an unrepresented loader startup dependency")


def read_source_loader_snapshots(
    entrypoint: Path, *, expected_entrypoint_sha256: str | None = None,
) -> tuple[dict[str, LoaderSnapshot], dict[str, str]]:
    """Resolve each inventory completely or record its independent blocker."""
    try:
        source = bind_source_file(entrypoint, "loader entrypoint")
        if expected_entrypoint_sha256 is not None and source.sha256 != expected_entrypoint_sha256:
            raise ValueError("loader entrypoint changed after ordinary report resolution")
        run = ET.fromstring(source.contents)
        setup = _setup(run)
        _scope(run, setup)
        asof = source_day(setup.get("asofDate", ""))
        input_path = _case_root(source.path) / setup.get("inputPath", "Input")
        # ORE initializes the common config and all configured CSV files
        # before any snapshot is written. An absent optional filename is an
        # empty source list; a named missing file (or structurally bad row)
        # aborts the whole loader, even if the row could never be selected.
        (market,) = _inputs(input_path, setup, "marketConfigFile", singleton=True, required=True)
        (curves,) = _inputs(input_path, setup, "curveConfigFile", singleton=True, required=True)
        mappings = read_loader_market_mappings(ET.fromstring(market.contents))
        curve_config = ET.fromstring(curves.contents)
        require_loader_curve_document(curve_config)
        reference_sources = _inputs(input_path, setup, "referenceDataFile", singleton=True)
        _require_empty_reference_data(reference_sources)
        quote_sources = _inputs(input_path, setup, "marketDataFile")
        fixing_sources = _inputs(input_path, setup, "fixingDataFile")
        dividend_sources = _inputs(input_path, setup, "dividendDataFile")
        imply_today = _loader_boolean(setup.get("implyTodaysFixings") or "N", "implyTodaysFixings")
        raw_cutoff = setup.get("fixingCutoff")  # Separate from runtime fixingCutOffDate.
        cutoff = source_day(raw_cutoff) if raw_cutoff else None
        quotes = read_raw_loader_rows(quote_sources)
        fixings = read_raw_loader_rows(fixing_sources)
        dividends = read_raw_loader_rows(dividend_sources, dividends=True)
    except _ERRORS as exc:
        return {}, dict.fromkeys(_NAMES, str(exc))

    sources = (source, market, curves, *reference_sources, *quote_sources, *fixing_sources, *dividend_sources)
    snapshots: dict[str, LoaderSnapshot] = {}
    blocked: dict[str, str] = {}
    try:
        rows = read_fixing_snapshot(fixings, asof=asof, imply_today=imply_today, cutoff=cutoff)
        snapshots[FIXINGS_FILENAME] = LoaderSnapshot(FIXINGS_FILENAME, render_fixings(rows), len(rows), sources)
    except _ERRORS as exc:
        blocked[FIXINGS_FILENAME] = str(exc)

    try:
        selectors = build_loader_quote_selectors(mappings, curve_config)
        rows = read_market_snapshot(quotes, asof=asof, selectors=selectors)
        snapshots[MARKET_DATA_FILENAME] = LoaderSnapshot(
            MARKET_DATA_FILENAME, render_market_data(rows), len(rows), sources)
    except _ERRORS as exc:
        blocked[MARKET_DATA_FILENAME] = str(exc)

    try:
        events = read_dividend_snapshot(dividends, selected_names=mappings.default_equity_names)
        snapshots[DIVIDENDS_FILENAME] = LoaderSnapshot(DIVIDENDS_FILENAME, render_dividends(events), len(events), sources)
    except _ERRORS as exc:
        blocked[DIVIDENDS_FILENAME] = str(exc)
    return snapshots, blocked


def attach_source_loader_snapshots(bundle):
    """A loader companion neither recalculates nor upgrades existing analytics."""
    active = set(bundle.requested_analytics)
    if not _REQUIRED <= active <= _ANALYTICS:
        return bundle
    snapshots, blocked = read_source_loader_snapshots(bundle.entrypoint, expected_entrypoint_sha256=bundle.source_sha256)
    reports = dict(bundle.reports)
    artifacts = list(bundle.artifacts)
    names = {name.casefold() for name in reports}
    published: set[str] = set()
    for filename in _NAMES:
        snapshot = snapshots.get(filename)
        diagnostic = blocked.get(filename)
        if filename.casefold() in names:
            snapshot = None
            diagnostic = "configured report collides with a canonical loader snapshot"
        if snapshot is not None:
            reports[filename] = snapshot.text
            published.add(filename)
        row = dict(
            name=f"loader_{filename.removesuffix('.csv')}", analytic="market_loader",
            requested=True, status="COMPLETE" if snapshot is not None else "UNSUPPORTED",
            output_files=(filename,) if snapshot is not None else (),
            row_count=snapshot.rows if snapshot is not None else None,
            blockers=() if snapshot is not None else (diagnostic,),
        )
        if snapshot is not None:
            row.update(
                scope="ordinary ORE CSV loader, independent of valuation or calibration completeness",
                source_sha256=[{"file": path.path.name, "sha256": path.sha256} for path in snapshot.sources],
            )
        else:
            row["unavailable_native_outputs"] = (filename,)
        artifacts.append(row)
    return replace(bundle, reports=reports, artifacts=tuple(artifacts),
                   complete=bundle.complete and published == set(_NAMES))
