"""Source-bound deterministic gate for the original Exposure EUR swaptions.

This adapter prices only the five European Swaption trades in the pinned
Exposure portfolio.  The other portfolio products and all stochastic
analytics remain explicit exclusions.  Pricing follows ORE's pinned
BlackMultiLegOptionEngine formula with the resolved EUR1D/EUR3M curves and
the configured 2D normal ATM volatility matrix.
"""
from __future__ import annotations
import csv
import io
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import QuantLib as ql
from ingot.market_builders.exposure_assembly import assemble_exposure_market
from ingot.reports.additional_result_schema import (NativeAdditionalResult, NativeAdditionalResultSet)
from ingot.reports.additional_result_serialization import (render_native_additional_results)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, NA, _maturity_time
from ingot.adapters.report_inputs.exposure_european_swaption_types import ExposureEuropeanSwaptionError

def _calendar(name: str) -> ql.Calendar:
    if name != "TARGET":
        raise ExposureEuropeanSwaptionError(f"unsupported calendar {name!r}")
    return ql.TARGET()

def _business_day_convention(name: str) -> int:
    values = {"Following": ql.Following, "ModifiedFollowing": ql.ModifiedFollowing,
              "Preceding": ql.Preceding, "Unadjusted": ql.Unadjusted}
    try:
        return values[name]
    except KeyError as exc:
        raise ExposureEuropeanSwaptionError(f"unsupported business day convention {name!r}") from exc

def _day_counter(name: str) -> ql.DayCounter:
    if name == "ACT/ACT":
        return ql.ActualActual(ql.ActualActual.ISDA)
    if name == "A360":
        return ql.Actual360()
    raise ExposureEuropeanSwaptionError(f"unsupported day counter {name!r}")

def _ql_date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)

def _py_date(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())

def _schedule(start: date, end: date, tenor: str, calendar: str,
              convention: str, rule: str) -> ql.Schedule:
    if rule != "Forward":
        raise ExposureEuropeanSwaptionError("only source Forward schedules are supported")
    try:
        return ql.Schedule(
            _ql_date(start), _ql_date(end), ql.Period(tenor), _calendar(calendar),
            _business_day_convention(convention), _business_day_convention(convention),
            ql.DateGeneration.Forward, False,
        )
    except RuntimeError as exc:
        raise ExposureEuropeanSwaptionError("cannot compile source swap schedule") from exc

def _source_swap_length(start: ql.Date, end: ql.Date) -> tuple[float, ql.Period]:
    if end <= start:
        raise ExposureEuropeanSwaptionError("swaption volatility tenor must be positive")
    # QuantLib 1.44 SwaptionVolatilityStructure::swapLength(Date, Date):
    # nearest whole month from actual date difference / 365.25.
    months = math.floor((end - start) / 365.25 * 12.0 + 0.5)
    months = max(months, 1)
    return months / 12.0, ql.Period(months, ql.Months)
