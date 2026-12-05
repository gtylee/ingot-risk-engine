"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter


def _date(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _continuous_day_count_time(reference_date: date, value_date: date,
                               day_counter_name: str) -> float:
    """Convert a calendar date using the explicitly named supported curve clock."""
    if value_date < reference_date:
        raise ValueError("scenario curve mapping cannot precede as-of")
    calendar_days = (value_date - reference_date).days
    day_counter_name = canonical_day_counter(day_counter_name)
    if day_counter_name == "ACT/360":
        return calendar_days / 360.0
    if day_counter_name == "ACT/365F":
        return calendar_days / 365.0
    if day_counter_name == "30/360-US":
        d1, d2 = reference_date.day, value_date.day
        last_feb1 = reference_date.month == 2 and d1 == monthrange(reference_date.year, 2)[1]
        last_feb2 = value_date.month == 2 and d2 == monthrange(value_date.year, 2)[1]
        if d1 == 31 or last_feb1:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if last_feb1 and last_feb2:
            d2 = 30
        return (360 * (value_date.year - reference_date.year)
                + 30 * (value_date.month - reference_date.month) + d2 - d1) / 360.0
    raise UnsupportedInputError(
        f"scenario date mapping does not support source day counter {day_counter_name!r}"
    )


def _period(text: str) -> ql.Period:
    match = re.fullmatch(r"\s*(\d+)\s*([DWMY])\s*", text.upper())
    if not match:
        raise UnsupportedInputError(f"unsupported tenor {text!r}")
    n, unit = int(match.group(1)), match.group(2)
    return ql.Period(n, {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[unit])


def _calendar(name: str) -> ql.Calendar:
    if name.upper() == "TARGET":
        return ql.TARGET()
    if name.upper() in {"UK", "UNITEDKINGDOM"}:
        return ql.UnitedKingdom()
    raise UnsupportedInputError(f"unsupported calendar {name!r}; supported calendars are TARGET and UK")


def _bday(name: str) -> int:
    table = {"F": ql.Following, "FOLLOWING": ql.Following,
             "MF": ql.ModifiedFollowing, "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
             "P": ql.Preceding, "PRECEDING": ql.Preceding,
             "U": ql.Unadjusted, "UNADJUSTED": ql.Unadjusted}
    try:
        return table[name.upper()]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported business-day convention {name!r}") from exc


def _day_counter(name: str) -> ql.DayCounter:
    normalized = name.strip().upper().replace(" ", "")
    if normalized in {"A360", "ACT/360", "ACTUAL/360"}:
        return ql.Actual360()
    if normalized in {"A365", "A365F", "ACT/365", "ACT/365F", "ACTUAL/365(FIXED)"}:
        return ql.Actual365Fixed()
    if normalized in {"30/360", "30U/360"}:
        return ql.Thirty360(ql.Thirty360.USA)
    raise UnsupportedInputError(f"unsupported day counter {name!r}")


def _fx_adjusted_value_date(request: RunRequest, trade: FXForward) -> date:
    """Apply the pair's declared FX spot-day calendar to its trade value date."""
    spot_days, calendar = _fx_spot_convention(request, (trade.bought_currency, trade.sold_currency))
    adjusted = calendar.advance(_date(trade.maturity), spot_days, ql.Days, ql.Following)
    return _pydate(adjusted)


def _fx_spot_convention(request: RunRequest, pair: tuple[str, str]) -> tuple[int, ql.Calendar]:
    conventions = ET.parse(request.conventions_file).getroot()
    for node in conventions.findall("./FX"):
        source = (node.findtext("./SourceCurrency") or "").strip().upper()
        target = (node.findtext("./TargetCurrency") or "").strip().upper()
        if {source, target} != set(pair):
            continue
        convention_id = (node.findtext("./Id") or "").strip()
        spot_days_text = (node.findtext("./SpotDays") or "").strip()
        if not spot_days_text:
            raise UnsupportedInputError(
                f"FX convention {convention_id!r} requires explicit SpotDays"
            )
        try:
            spot_days = int(spot_days_text)
            points_factor = float((node.findtext("./PointsFactor") or "").strip())
        except ValueError as exc:
            raise UnsupportedInputError(
                f"invalid SpotDays or PointsFactor in FX convention {convention_id!r}"
            ) from exc
        if spot_days < 0 or not isfinite(points_factor):
            raise UnsupportedInputError(
                f"invalid SpotDays or PointsFactor in FX convention {convention_id!r}"
            )
        calendar_text = (node.findtext("./AdvanceCalendar") or "").strip()
        if not calendar_text:
            return spot_days, ql.NullCalendar()
        names = [name.strip() for name in calendar_text.split(",") if name.strip()]
        if not names:
            return spot_days, ql.NullCalendar()
        calendars = [_calendar(name) for name in names]
        calendar = calendars[0]
        for other in calendars[1:]:
            calendar = ql.JointCalendar(calendar, other, ql.JoinHolidays)
        return spot_days, calendar
    raise UnsupportedInputError(f"no explicit FX convention for {pair[0]}/{pair[1]}")
