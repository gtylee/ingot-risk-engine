"""Source-typed equity evidence for deferred linear Exposure calibration."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.adapters.exposure_calendar_guard import exposure_calendar_source
from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments
from ingot.adapters.report_inputs.source_calibration_capture import CalibrationCapture, CalibrationFamily
from ingot.adapters.report_inputs.source_equity_calibration import build_source_equity_calibration
from ingot.conventions.ore_calendar_aliases import resolve_exact_ore_primitive_calendar


def _require_bound_calendar(assembly) -> bool:
    path = assembly.source_files.get("calendarAdjustment")
    if path is None:
        return False
    raw, bound = exposure_calendar_source(path, entrypoint=assembly.entrypoint)
    if raw is None or not bound:
        raise ValueError("deferred equity evidence requires preflight-bound calendarAdjustment")
    # The worker has already applied the literal primitive edits before building
    # the physical forecasting curves. ATM tenor rolls use that same live state.
    # Native MarketDatum equity dividend/forward tenor rolls use WeekendsOnly;
    # keep amendments to that shared market-quote calendar outside this scope.
    weekends = resolve_exact_ore_primitive_calendar("WeekendsOnly")
    if any(resolve_exact_ore_primitive_calendar(name) == weekends and (holidays or business)
           for name, holidays, business in parse_calendar_adjustments(
               raw, strict_iso_dates=True, exact_native_names=True)):
        raise ValueError("deferred equity evidence does not cover amended WeekendsOnly quote maturities")
    return True


def deferred_equity_evidence(assembly, source):
    """Collect measured rows without emitting scoped or canonical CSVs."""
    try:
        if source.findall("./Analytics/Analytic[@type='curves']"
                          "/Parameter[@name='todaysMarketCalibrationPrecision']"):
            raise ValueError("deferred equity evidence requires default native precision")
        bound = _require_bound_calendar(assembly)
        precision = 8
        capture = CalibrationCapture()
        _, artifacts = build_source_equity_calibration(
            assembly, precision=precision, capture=capture, bound_calendars=bound)
        if not artifacts:
            return None
        (status,) = artifacts
        blockers = [*status["blockers"], *capture.blockers]
        details = {item["reference"]: item for item in status["objects"]}
        objects = []
        order = {CalibrationFamily.DIVIDEND: 0, CalibrationFamily.EQUITY_VOL: 1}
        keys = sorted(capture.evidence, key=lambda key: (order[key.family], key.wire_key[1]))
        for key in keys:
            ev = capture.evidence[key]
            rows = ev.wire_rows(precision=precision)
            objects.append({**details[key.reference], "wire_key": key.wire_key,
                            "row_count": len(rows), "rows": rows})
        return {"scope": "source-demanded equity dividends and no-grid ATM metadata; no CSV publication",
                "precision": precision, "objects": tuple(objects), "blockers": tuple(blockers),
                "preflight_bound_calendar": bound, "source_sha256": status["source_sha256"]}
    except (ET.ParseError, ValueError, RuntimeError, ArithmeticError, KeyError, OSError) as exc:
        return {"objects": (), "blockers": (str(exc),)}
