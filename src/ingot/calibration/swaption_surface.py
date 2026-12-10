"""Typed ATM swaption surface inputs and the shared matrix construction kernel.

Direct normal, unshifted and tenor-shifted Black lognormal matrices are supported.
The surface clock selects observed volatilities; premium and model clocks
are deliberately not part of this recipe.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite

import QuantLib as ql

from ingot.calibration.swaption_targets import SwapIndexCalibrationConvention
from ingot.market.ql_conventions import _bday, _calendar, _day_counter, _period
from ingot.scenario_identity import canonical_day_counter


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _quote_type(value: str) -> str:
    normalized = _text(value, "quote type").casefold()
    types = {"normal": "Normal", "lognormal": "Lognormal",
             "shiftedlognormal": "ShiftedLognormal"}
    if normalized not in types:
        raise ValueError("only direct Normal, Lognormal and ShiftedLognormal ATM surfaces are supported")
    return types[normalized]


def _periods(values: tuple[str, ...]) -> tuple[ql.Period, ...]:
    periods = tuple(_period(value) for value in values)
    if not periods or any(period.length() <= 0 for period in periods):
        raise ValueError("surface tenors must be nonempty and positive")
    return periods


def build_swaption_matrix(
    *,
    asof: date,
    calendar: ql.Calendar,
    business_day_convention: int,
    day_counter: ql.DayCounter,
    option_tenors: tuple[str, ...],
    swap_tenors: tuple[str, ...],
    volatilities: tuple[tuple[float, ...], ...],
    quote_type: str,
    flat_extrapolation: bool,
    tenor_shifts: tuple[float, ...] = (),
) -> ql.SwaptionVolatilityMatrix:
    """Build a direct QL matrix from already-resolved surface coordinates."""
    options, terms = _periods(option_tenors), _periods(swap_tenors)
    if (len(volatilities) != len(options)
            or any(len(row) != len(terms) for row in volatilities)
            or any(not isfinite(v) or v <= 0 for row in volatilities for v in row)):
        raise ValueError("surface requires a rectangular matrix of finite positive decimal volatilities")
    if type(flat_extrapolation) is not bool:
        raise ValueError("surface extrapolation policy must be explicit")
    qdate = ql.Date.from_date(asof)
    dates = tuple(calendar.advance(qdate, tenor, business_day_convention) for tenor in options)
    if any(b <= a for a, b in zip(dates, dates[1:])) or dates[0] <= qdate:
        raise ValueError("surface option dates must strictly increase")
    term_months = tuple(period.length() * (12 if period.units() == ql.Years else 1)
                        for period in terms)
    if any(period.units() not in {ql.Months, ql.Years} for period in terms):
        raise ValueError("surface swap terms must be in years or months")
    if any(b <= a for a, b in zip(term_months, term_months[1:])):
        raise ValueError("surface swap terms must strictly increase")
    source_type = _quote_type(quote_type)
    shifts = tuple(float(value) for value in tenor_shifts)
    if source_type == "ShiftedLognormal":
        if len(shifts) != len(terms) or any(not isfinite(x) or x < 0 for x in shifts):
            raise ValueError("shifted lognormal surface requires one nonnegative finite shift per swap tenor")
    elif shifts:
        raise ValueError("shift quotes require a ShiftedLognormal surface")
    # ORE direct ATM shift quotes have a swap-tenor coordinate only.
    shift_matrix = [list(shifts) for _ in options] if shifts else []
    matrix = [[ql.QuoteHandle(ql.SimpleQuote(value)) for value in row]
              for row in volatilities]
    surface = ql.SwaptionVolatilityMatrix(
        qdate, calendar, business_day_convention, list(options), list(terms), matrix,
        day_counter, flat_extrapolation,
        ql.Normal if source_type == "Normal" else ql.ShiftedLognormal,
        shift_matrix,
    )
    if flat_extrapolation:
        surface.enableExtrapolation()
    return surface


@dataclass(frozen=True, slots=True)
class SwaptionVolRecipe:
    """Source-native rectangular ATM quotes in decimal volatility units."""

    surface_id: str
    asof: date
    option_tenors: tuple[str, ...]
    swap_tenors: tuple[str, ...]
    volatilities: tuple[tuple[float, ...], ...]
    short_index: SwapIndexCalibrationConvention
    long_index: SwapIndexCalibrationConvention
    calendar: str
    business_day_convention: str
    day_count: str
    quote_type: str
    extrapolate: bool = False
    tenor_shifts: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "surface_id", _text(self.surface_id, "surface_id"))
        if not isinstance(self.asof, date) or isinstance(self.asof, datetime):
            raise ValueError("surface asof must be a calendar date")
        if not isinstance(self.short_index, SwapIndexCalibrationConvention) or not isinstance(
            self.long_index, SwapIndexCalibrationConvention
        ):
            raise TypeError("surface requires explicit short and long swap-index conventions")
        if self.short_index.currency != self.long_index.currency:
            raise ValueError("surface swap-index currencies differ")
        if self.short_index.swap_index_name == self.long_index.swap_index_name and self.short_index != self.long_index:
            raise ValueError("one swap-index identity cannot have different conventions")
        if (self.short_index.averaging_method != self.long_index.averaging_method):
            raise ValueError("mixed overnight/term or overnight averaging methods are unsupported")
        for name in ("option_tenors", "swap_tenors"):
            values = tuple(_text(value, name).upper() for value in getattr(self, name))
            _periods(values)
            object.__setattr__(self, name, values)
        rows = tuple(tuple(float(v) for v in row) for row in self.volatilities)
        object.__setattr__(self, "volatilities", rows)
        object.__setattr__(self, "calendar", _text(self.calendar, "calendar"))
        object.__setattr__(self, "business_day_convention", _text(
            self.business_day_convention, "business_day_convention"))
        object.__setattr__(self, "day_count", canonical_day_counter(self.day_count))
        object.__setattr__(self, "quote_type", _quote_type(self.quote_type))
        object.__setattr__(self, "tenor_shifts", tuple(float(v) for v in self.tenor_shifts))
        # Validate full matrix and coordinate geometry immediately.
        self.build()

    @property
    def currency(self) -> str:
        return self.long_index.currency

    @property
    def source_digest(self) -> str:
        return sha256(repr(self).encode("utf-8")).hexdigest()

    def build(self) -> ql.SwaptionVolatilityMatrix:
        return build_swaption_matrix(
            asof=self.asof,
            calendar=_calendar(self.calendar),
            business_day_convention=_bday(self.business_day_convention),
            day_counter=_day_counter(self.day_count),
            option_tenors=self.option_tenors,
            swap_tenors=self.swap_tenors,
            volatilities=self.volatilities,
            quote_type=self.quote_type,
            flat_extrapolation=self.extrapolate,
            tenor_shifts=self.tenor_shifts,
        )


__all__ = ["SwaptionVolRecipe", "build_swaption_matrix"]
