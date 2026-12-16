"""Reject unrepresented calendar adjustments before original Exposure valuation."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET

from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments
from ingot.adapters.ore_exposure_source import _parameter
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.conventions.calendar_adjustments import (
    CalendarAdjustment, applied_calendar_adjustments,
)
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class ExposureCalendarPreflight:
    """Bound raw entrypoint, calendar bytes and parsed native adjustments."""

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


def preflight_exposure_calendars(source: Path) -> ExposureCalendarPreflight:
    """Bind and validate raw Exposure calendar setup before economic dispatch."""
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
    case_root = source.parent.parent if source.parent.name == "Input" else source.parent
    selection = Path(_parameter(setup, "inputPath", default="Input"))
    calendar_path = case_root / selection / value
    try:
        calendar = bind_source_file(calendar_path, "Exposure calendarAdjustment")
        adjustments = parse_calendar_adjustments(
            calendar.contents, strict_iso_dates=True, exact_native_names=True,
        )
    except (ET.ParseError, ValueError, TypeError, OSError) as exc:
        raise UnsupportedInputError(f"Exposure calendarAdjustment preflight: {exc}") from exc
    return ExposureCalendarPreflight(entry, calendar_path, calendar, adjustments)

# Immutable data for the current public report preparation only. Standalone
# source/model reads have no binding and retain their existing behavior.
_BOUND: ContextVar[ExposureCalendarPreflight | None] = ContextVar(
    "bound_exposure_calendar", default=None)


@contextmanager
def exposure_calendar_preflight(source: Path, capability: str) -> Iterator[None]:
    """Apply source calendars around report construction and verify source bytes."""
    if not (capability.startswith("exposure_") or capability in {
            "equity_mixed_xva", "ordinary_ccs_pricing"}):
        yield
        return
    proof = preflight_exposure_calendars(source)
    token = _BOUND.set(proof)
    try:
        with applied_calendar_adjustments(
                proof.adjustments,
                calendar_resolver=resolve_exact_ore_primitive_calendar,
                require_pristine=True):
            proof.assert_sources_unchanged()
            yield
            proof.assert_sources_unchanged()
    finally:
        _BOUND.reset(token)


def exposure_calendar_source(
    path: Path | None, *, entrypoint: Path | None = None,
) -> tuple[bytes | None, bool]:
    """Return raw source and whether this transaction bound its exact syntax."""
    proof = _BOUND.get()
    if proof is None or entrypoint is None or entrypoint.resolve() != proof.entrypoint.path:
        return (None if path is None else path.read_bytes()), False
    selected = proof.calendar
    if path is None and selected is None:
        return None, True
    if path is None or selected is None or path.resolve() != selected.path:
        raise UnsupportedInputError("Exposure calendarAdjustment path differs from preflight")
    return selected.contents, True


def bound_exposure_calendar_adjustments(
    path: Path | None, *, entrypoint: Path | None = None,
) -> tuple[CalendarAdjustment, ...] | None:
    """Return adjustments only inside the matching, source-bound CLI preflight."""
    proof = _BOUND.get()
    if proof is None or entrypoint is None or entrypoint.resolve() != proof.entrypoint.path:
        return None
    proof.assert_sources_unchanged()
    selected = proof.calendar
    if path is None and selected is None:
        return ()
    if path is None or selected is None or path.resolve() != selected.path:
        return None
    return proof.adjustments
