"""Reject unrepresented calendar adjustments before original Exposure valuation."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments
from ingot.adapters.ore_exposure_source import _parameter
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.conventions.calendar_adjustments import (
    CalendarAdjustment, EffectiveCalendarAdjustment, _in_isolated_cli_calendar_worker,
    applied_calendar_adjustments, require_inert_calendar_adjustments,
)
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar
from ingot.errors import UnsupportedInputError


LINEAR_EXPOSURE = "exposure_linear_lgm_original"
ISOLATED_EXPOSURE_CAPABILITIES = frozenset({LINEAR_EXPOSURE, "exposure_ccs_original", "exposure_ccs_saved_xva"})


@dataclass(frozen=True, slots=True)
class ExposureCalendarPreflight:
    """The raw entrypoint and optional calendar bytes proved before pricing."""

    entrypoint: BoundSourceFile
    calendar_path: Path | None = None
    calendar: BoundSourceFile | None = None
    adjustments: tuple[CalendarAdjustment, ...] = ()

    def assert_sources_unchanged(self) -> None:
        current = bind_source_file(self.entrypoint.path, "Exposure entrypoint")
        if current != self.entrypoint:
            raise UnsupportedInputError("Exposure entrypoint changed after calendarAdjustment preflight")
        if self.calendar_path is not None:
            selected = bind_source_file(self.calendar_path, "Exposure calendarAdjustment")
            if selected != self.calendar:
                raise UnsupportedInputError("Exposure calendarAdjustment changed after preflight")


def _bind_exposure_calendars(source: Path, *, paths: OreRunPaths | None = None) -> ExposureCalendarPreflight:
    """Bind and validate the raw Exposure calendar input without mutating calendars."""
    entry = bind_source_file(source, "Exposure entrypoint")
    root = ET.fromstring(entry.contents)
    setups = root.findall("Setup")
    if root.tag != "ORE" or len(setups) != 1:
        raise UnsupportedInputError("Exposure calendarAdjustment requires an unambiguous Setup")
    setup = setups[0]
    selectors = setup.findall("Parameter[@name='calendarAdjustment']")
    if any(len(node) or set(node.attrib) != {"name"} for node in selectors):
        raise UnsupportedInputError("unsupported Exposure calendarAdjustment declaration")
    value = _parameter(setup, "calendarAdjustment", default="")
    if not value:
        return ExposureCalendarPreflight(entry)
    if source.parent.name.casefold() == "input" and source.parent.name != "Input":
        raise UnsupportedInputError("Exposure calendarAdjustment input directory must use exact Input spelling")
    input_dir = (paths or OreRunPaths.bind(source, root)).input_dir
    calendar_path = input_dir / value
    try:
        calendar = bind_source_file(calendar_path, "Exposure calendarAdjustment")
        adjustments = parse_calendar_adjustments(
            calendar.contents, strict_iso_dates=True, exact_native_names=True,
        )
    except (ET.ParseError, ValueError, TypeError, OSError) as exc:
        raise UnsupportedInputError(f"Exposure calendarAdjustment preflight: {exc}") from exc
    return ExposureCalendarPreflight(entry, calendar_path, calendar, adjustments)


def preflight_exposure_calendars(source: Path, *, paths: OreRunPaths | None = None) -> ExposureCalendarPreflight:
    """Prove absent or strictly inert raw Exposure calendar setup before valuation."""
    proof = _bind_exposure_calendars(source, paths=paths)
    try:
        require_inert_calendar_adjustments(
            proof.adjustments, calendar_resolver=resolve_exact_ore_primitive_calendar,
        )
    except ValueError as exc:
        raise UnsupportedInputError(f"Exposure calendarAdjustment preflight: {exc}") from exc
    return proof


def needs_exposure_calendar_worker(source: Path, *, paths: OreRunPaths | None = None) -> bool:
    try:
        preflight_exposure_calendars(source, paths=paths)
    except UnsupportedInputError as exc:
        if isinstance(exc.__cause__, EffectiveCalendarAdjustment):
            return True
        # The ordinary Exposure preflight owns malformed-source diagnostics.
    return False

# Immutable data for the current public report preparation only. Standalone
# source/model reads have no binding and retain their existing behavior.
_BOUND: ContextVar[ExposureCalendarPreflight | None] = ContextVar(
    "bound_exposure_calendar", default=None)


@contextmanager
def exposure_calendar_preflight(source: Path, capability: str, *, paths: OreRunPaths | None = None) -> Iterator[None]:
    """Bind calendar bytes before economic dispatch and verify them before return."""
    if not (capability.startswith("exposure_") or capability in {"equity_mixed_xva", "ordinary_ccs_pricing"}):
        yield
        return
    isolated = capability in ISOLATED_EXPOSURE_CAPABILITIES and _in_isolated_cli_calendar_worker()
    proof = (_bind_exposure_calendars(source, paths=paths) if isolated
             else preflight_exposure_calendars(source, paths=paths))
    scope = applied_calendar_adjustments(
        proof.adjustments, calendar_resolver=resolve_exact_ore_primitive_calendar, require_pristine=True,
    ) if isolated else nullcontext()
    with scope:
        token = _BOUND.set(proof)
        try:
            yield
            proof.assert_sources_unchanged()
        finally:
            _BOUND.reset(token)


def exposure_calendar_source(
    path: Path | None, *, entrypoint: Path | None = None,
) -> tuple[bytes | None, bool]:
    """Return raw source and whether the transaction proved it inert or has already applied it."""
    proof = _BOUND.get()
    if proof is None or entrypoint is None or entrypoint.resolve() != proof.entrypoint.path:
        return (None if path is None else path.read_bytes()), False
    selected = proof.calendar
    if path is None and selected is None:
        return None, True
    if path is None or selected is None or path.resolve() != selected.path:
        raise UnsupportedInputError("Exposure calendarAdjustment path differs from preflight")
    return selected.contents, True
