"""Canonical ORE calibration detail rows for measured zero-inflation curves."""
from __future__ import annotations

from dataclasses import dataclass

from ingot.market.inflation_evidence import ZeroInflationCalibrationEvidence
from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS
from ingot.reports.schema import csv_report, name


@dataclass(frozen=True, slots=True)
class CpiCalibrationDetails:
    market_object_id: str
    calendar: str
    evidence: ZeroInflationCalibrationEvidence

    def __post_init__(self):
        name(self.market_object_id, "inflation curve ID")
        name(self.calendar, "inflation calibration calendar")
        if not isinstance(self.evidence, ZeroInflationCalibrationEvidence):
            raise ValueError("CPI calibration details need captured zero-inflation evidence")


def cpi_calibration_detail_rows(
    curves: tuple[CpiCalibrationDetails, ...], *, precision: int,
) -> tuple[tuple[str, ...], ...]:
    """Return native-schema cells in supplied calibrated-object order."""
    if type(precision) is not int or not 0 <= precision <= 15:
        raise ValueError("calibration precision must be an integer from 0 to 15")
    if (not curves or any(not isinstance(c, CpiCalibrationDetails) for c in curves)
            or len({c.market_object_id for c in curves}) != len(curves)):
        raise ValueError("CPI report needs distinct computed calibration objects")
    rows = []
    for calibration in curves:
        evidence = calibration.evidence
        prefix = ("inflationCurve", calibration.market_object_id)
        def add(field, value, kind, key1="", key2=""):
            cell = format(value, f".{precision}f") if kind == "double" else value
            rows.append((*prefix, field, key1, key2, "", kind, cell))

        add("dayCounter", evidence.day_counter, "string")
        add("calendar", calibration.calendar, "string")
        add("baseDate", evidence.base_date.isoformat(), "date")
        add("baseCpi", evidence.base_cpi, "double")
        for pillar in evidence.pillars:
            date, quote = pillar.pillar_date.isoformat(), pillar.quote_id
            add("time", pillar.time, "double", date, quote)
            add("zeroRate", pillar.zero_rate, "double", date, quote)
            add("cpi", pillar.cpi, "double", date, quote)
            add("mdQuote", pillar.quote_value, "double", date, quote)
    return tuple(rows)


def render_cpi_calibration_details(curves: tuple[CpiCalibrationDetails, ...], *, precision: int) -> str:
    return csv_report(MARKET_CALIBRATION_COLUMNS, cpi_calibration_detail_rows(curves, precision=precision))
