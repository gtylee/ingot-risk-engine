"""Post-source swaption helper geometry and typed native calibration targets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite, sqrt
from typing import Callable

import QuantLib as ql

from ingot.calibration.lgm.swaption import (
    DateDiscountCurve, compile_instrument, normal_vol_from_price,
)
from ingot.calibration.lgm.types import (
    OvernightSwaptionConvention, SwaptionConvention, SwaptionInstrument,
    SwaptionModelProfile, SwaptionQuote,
)
from ingot.conventions.indices import make_index, resolve_index
from ingot.market.ql_conventions import _period
from ingot.scenario_identity import canonical_day_counter


def tenor_years(value: ql.Period) -> float:
    if value.units() == ql.Years:
        return float(value.length())
    if value.units() == ql.Months:
        return value.length() / 12.0
    raise ValueError("unsupported day/week swaption helper term; use months or years")


def _fixed_frequency(value: str) -> str:
    key = value.strip().upper()
    names = {"ANNUAL": "1Y", "12M": "1Y", "SEMIANNUAL": "6M",
             "QUARTERLY": "3M", "MONTHLY": "1M"}
    key = names.get(key, key)
    if key not in {"1Y", "6M", "3M", "1M"}:
        raise ValueError(f"unsupported fixed frequency {value!r}")
    return key


def _fixed_day_count(value: str) -> str:
    normalized = value.strip().upper().replace(" ", "")
    if normalized in {"30/360(BONDBASIS)", "30/360BONDBASIS"}:
        return "30/360 BOND BASIS"
    if normalized in {"30/360", "30U/360", "30/360-US"}:
        return "30/360"
    key = canonical_day_counter(value)
    if key not in {"ACT/360", "ACT/365F"}:
        raise ValueError(f"unsupported swap fixed day count {value!r}")
    return key


@dataclass(frozen=True, slots=True)
class SwapIndexTerms:
    """Resolved source conventions, independent of XML."""
    index: ql.IborIndex
    name: str
    fixed_frequency: str
    fixed_day_counter: str
    settlement_days: int | None = None
    averaging_method: str | None = None


@dataclass(frozen=True, slots=True)
class HelperCoordinates:
    surface_expiry: ql.Date
    surface_term_years: float
    helper_expiry: ql.Date
    helper_start: ql.Date
    helper_end: ql.Date
    swap_index_name: str
    terms: SwapIndexTerms
    dated_term: bool


def resolve_helper_geometry(
    *,
    asof: date,
    expiry: date | str,
    term: date | str,
    surface: ql.SwaptionVolatilityStructure,
    short_name: str,
    long_name: str,
    resolve_terms: Callable[[str], SwapIndexTerms],
    use_long_overnight_settlement: bool = False,
) -> HelperCoordinates:
    """Resolve surface coordinates separately from actual swaption helper dates.

    The dated swap length uses the long-index value date and native whole-
    month rounding. The selected short/long index determines underlying
    coupon geometry. The ORE adapter explicitly requests its historical
    long-index O/N spot lag, whereas native recipes use the selected lag.
    """
    short_threshold = tenor_years(_period(short_name.rsplit("-", 1)[-1]))
    long_terms = resolve_terms(long_name)
    explicit_expiry = isinstance(expiry, date)
    dated_term = isinstance(term, date)
    surface_expiry = (ql.Date.from_date(expiry) if explicit_expiry
                      else surface.optionDateFromTenor(_period(expiry)))
    if dated_term:
        index = long_terms.index
        calendar = index.fixingCalendar()
        if long_terms.settlement_days is None or use_long_overnight_settlement:
            tmp_start = index.valueDate(calendar.adjust(surface_expiry))
        else:
            tmp_start = calendar.advance(surface_expiry, long_terms.settlement_days,
                                         ql.Days, index.businessDayConvention())
        source_end = max(ql.Date.from_date(term), tmp_start + ql.Period("1M"))
        term_years = int((source_end - tmp_start) / 365.25 * 12.0 + 0.5) / 12.0
        if term_years <= 0:
            raise ValueError("dated swaption term must resolve to a positive swap length")
        term_period = None
    else:
        source_end = None
        term_period = _period(term)
        term_years = tenor_years(term_period)
    if term_years <= 0:
        raise ValueError("swaption term must be positive")
    selected_name = long_name if int(term_years + 0.5) > short_threshold else short_name
    terms = long_terms if selected_name == long_name else resolve_terms(selected_name)
    if terms.averaging_method != long_terms.averaging_method:
        raise ValueError("mixed overnight/term or overnight averaging modes are unsupported")
    index = terms.index
    calendar = index.fixingCalendar()
    bdc = index.businessDayConvention()
    helper_expiry = (surface_expiry if dated_term or explicit_expiry
                     else calendar.advance(ql.Date.from_date(asof), _period(expiry), bdc))
    lag = (long_terms.settlement_days if use_long_overnight_settlement and terms.averaging_method
           else terms.settlement_days)
    if lag is None:
        start = index.valueDate(calendar.adjust(helper_expiry))
    else:
        start = calendar.advance(helper_expiry, lag, ql.Days, bdc)
    end = (calendar.adjust(source_end, bdc) if dated_term
           else calendar.advance(start, term_period, bdc))
    if start >= end or helper_expiry <= ql.Date.from_date(asof):
        raise ValueError("selected swaption helper must have positive expiry and swap length")
    return HelperCoordinates(surface_expiry, term_years, helper_expiry, start, end,
                             selected_name, terms, dated_term)


@dataclass(frozen=True, slots=True)
class SwapIndexCalibrationConvention:
    """Named swap index, independent discount/projection roles and spot lag."""

    swap_index_name: str
    floating_index_name: str
    fixed_frequency: str
    fixed_day_count: str
    discount_curve_id: str
    projection_curve_id: str
    settlement_days: int | None = None
    averaging_method: str | None = None
    coupon_projection: str = "at_par"

    def __post_init__(self) -> None:
        for name in ("swap_index_name", "floating_index_name", "discount_curve_id", "projection_curve_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            object.__setattr__(self, name, value.strip())
        for name in ("swap_index_name", "floating_index_name"):
            object.__setattr__(self, name, getattr(self, name).upper())
        metadata = resolve_index(self.floating_index_name)
        SwaptionModelProfile(metadata.currency, "explicit", self.swap_index_name,
                             self.floating_index_name)
        if tenor_years(_period(self.swap_index_name.rsplit("-", 1)[-1])) <= 0:
            raise ValueError("swap index base tenor must be positive")
        object.__setattr__(self, "fixed_frequency", _fixed_frequency(self.fixed_frequency))
        object.__setattr__(self, "fixed_day_count", _fixed_day_count(self.fixed_day_count))
        if self.settlement_days is not None and (type(self.settlement_days) is not int
                                                  or self.settlement_days < 0):
            raise ValueError("swap index settlement_days must be a nonnegative integer")
        if self.coupon_projection not in {"indexed", "at_par"}:
            raise ValueError("coupon_projection must be indexed or at_par")
        if metadata.overnight:
            if (self.averaging_method not in {"compound", "simple_telescopic"}
                    or self.settlement_days is None or self.coupon_projection != "at_par"):
                raise ValueError("overnight swap index requires explicit averaging, spot lag and at_par projection")
        elif self.averaging_method is not None:
            raise ValueError("term index cannot declare overnight averaging")

    @property
    def currency(self) -> str:
        return resolve_index(self.floating_index_name).currency

    def resolved_terms(self) -> SwapIndexTerms:
        index = make_index(self.floating_index_name)
        return SwapIndexTerms(index, self.floating_index_name,
                              self.fixed_frequency, self.fixed_day_count,
                              self.settlement_days, self.averaging_method)


@dataclass(frozen=True, slots=True)
class SwaptionCalibrationTarget:
    """One physical European swaption, expiry and term as dates or periods."""

    target_id: str
    expiry: date | str
    term: date | str
    strike: float | None = None
    payer: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id.strip():
            raise ValueError("target_id must be nonempty")
        for name in ("expiry", "term"):
            value = getattr(self, name)
            if isinstance(value, str):
                value = value.strip().upper()
                period = _period(value)
                if period.length() <= 0:
                    raise ValueError("target periods must be positive")
                if name == "term":
                    tenor_years(period)
                object.__setattr__(self, name, value)
            elif not isinstance(value, date) or isinstance(value, datetime):
                raise ValueError("target coordinates must be calendar dates or period strings")
        if self.strike is not None and (not isfinite(self.strike) or isinstance(self.strike, bool)):
            raise ValueError("target strike must be finite or None for ATM")
        if type(self.payer) is not bool:
            raise ValueError("target payer must be boolean")
        object.__setattr__(self, "target_id", self.target_id.strip())


def surface_target_volatility(
    surface: ql.SwaptionVolatilityStructure, coordinates: HelperCoordinates,
    *, term: date | str,
) -> float:
    """Select volatility on the surface clock, not the premium/model clock."""
    if coordinates.dated_term:
        vol = surface.volatility(surface.timeFromReference(coordinates.surface_expiry),
                                 coordinates.surface_term_years, 0.0)
    else:
        vol = surface.volatility(coordinates.surface_expiry, _period(term), 0.0)
    if not isfinite(vol) or vol <= 0:
        raise ValueError("selected surface volatility must be finite and positive")
    return float(vol)


def surface_target_shift(
    surface: ql.SwaptionVolatilityStructure, coordinates: HelperCoordinates,
    *, term: date | str,
) -> float:
    """Use the same source coordinates as volatility selection."""
    if surface.volatilityType() == ql.Normal:
        return 0.0
    if coordinates.dated_term:
        shift = surface.shift(surface.timeFromReference(coordinates.surface_expiry),
                              coordinates.surface_term_years)
    else:
        shift = surface.shift(coordinates.surface_expiry, _period(term))
    if not isfinite(shift) or shift < 0:
        raise ValueError("selected surface shift must be finite and nonnegative")
    return float(shift)


def resolve_swaption_instrument(
    *,
    target: SwaptionCalibrationTarget,
    coordinates: HelperCoordinates,
    selected: SwapIndexCalibrationConvention,
    surface_calendar: str,
    source_volatility: float,
    quote_type: str,
    asof: date,
    model_day_count: str,
    premium_day_count: str,
    discount_curve: DateDiscountCurve,
    projection_curve: DateDiscountCurve,
    quote_provenance: str,
    source_shift: float = 0.0,
) -> SwaptionInstrument:
    """Compile one dated helper using the common coupon and pricing kernels."""
    index = coordinates.terms.index
    bdc_names = {ql.Following: "Following", ql.ModifiedFollowing: "ModifiedFollowing",
                 ql.Unadjusted: "Unadjusted"}
    if index.businessDayConvention() not in bdc_names:
        raise ValueError("selected index has unsupported helper business-day convention")
    bdc = bdc_names[index.businessDayConvention()]
    fixed_frequency = _fixed_frequency(selected.fixed_frequency)
    overnight = selected.averaging_method is not None
    floating_period = (fixed_frequency if overnight else
                       str(index.tenor().length()) + ("M" if index.tenor().units() == ql.Months else "Y"))
    parameters = dict(
        profile=SwaptionModelProfile(selected.currency, surface_calendar,
                                    selected.swap_index_name, selected.floating_index_name),
        fixed_frequency=fixed_frequency,
        fixed_day_count=selected.fixed_day_count,
        business_day_convention=bdc,
        model_day_count=model_day_count,
        floating_frequency=floating_period,
        floating_business_day_convention=bdc,
        floating_payment_convention="Following" if overnight else bdc,
        floating_day_count=canonical_day_counter(index.dayCounter().name()),
        floating_fixing_days=int(index.fixingDays()),
        coupon_projection=selected.coupon_projection,
        # Only explicitly requested strikes are valued with a flat ATM quote.
        smile_policy="flat_normal" if target.strike is not None else "atm_only",
    )
    convention = (OvernightSwaptionConvention(**parameters, averaging_method=selected.averaging_method)
                  if overnight else SwaptionConvention(**parameters))
    quote = SwaptionQuote(
        quote_id=target.target_id,
        expiry=coordinates.helper_expiry.to_date(),
        swap_start=coordinates.helper_start.to_date(),
        swap_end=coordinates.helper_end.to_date(),
        strike=target.strike,
        normal_volatility=source_volatility if quote_type == "Normal" else 0.0,
        payer=target.payer,
        provenance=quote_provenance,
        volatility_reference_date=asof,
        volatility_day_counter=premium_day_count,
    )
    instrument = compile_instrument(quote, asof, discount_curve, convention,
                                    projection_curve=projection_curve)
    if quote_type == "Normal":
        return instrument
    if quote_type not in {"Lognormal", "ShiftedLognormal"}:
        raise ValueError("unsupported source quote type")
    strike = instrument.quote.strike
    if not isfinite(source_shift) or source_shift < 0 or (quote_type == "Lognormal" and source_shift):
        raise ValueError("Black target shift differs from its source quote type")
    if instrument.forward + source_shift <= 0 or strike + source_shift <= 0:
        raise ValueError("Black target requires positive shifted forward and strike")
    price = float(ql.blackFormula(
        ql.Option.Call if target.payer else ql.Option.Put, strike, instrument.forward,
        source_volatility * sqrt(instrument.quote_expiry_time), instrument.annuity, source_shift,
    ))
    equivalent = normal_vol_from_price(
        price, instrument.forward, strike, instrument.quote_expiry_time,
        instrument.annuity, target.payer,
    )
    from dataclasses import replace
    resolved = replace(instrument, quote=replace(instrument.quote, normal_volatility=equivalent),
                       target_price=price)
    return resolved


__all__ = ["SwapIndexCalibrationConvention", "SwaptionCalibrationTarget",
           "HelperCoordinates", "SwapIndexTerms", "resolve_helper_geometry",
           "surface_target_volatility", "surface_target_shift", "resolve_swaption_instrument"]
