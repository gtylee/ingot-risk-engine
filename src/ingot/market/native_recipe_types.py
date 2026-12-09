"""Typed native quote-curve recipes, without source or built curve handles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _currency, _text
from ingot.market_builders.helper_curve import HelperPillar


def _quote_fields(quote) -> None:
    object.__setattr__(quote, "quote_id", _text(quote.quote_id, "quote identifier"))
    object.__setattr__(quote, "tenor", _text(quote.tenor, "helper tenor"))
    if type(quote.rate) is bool or not isfinite(float(quote.rate)):
        raise ValueError("helper rate must be finite")
    object.__setattr__(quote, "rate", float(quote.rate))
    if (ql.Period(quote.tenor).length() <= 0 or type(quote.settlement_days) is not int
            or quote.settlement_days < 0 or type(quote.end_of_month) is not bool):
        raise ValueError("helper tenor, settlement days and EOM rule must be valid")
    _calendar(quote.calendar)
    _convention(quote.convention)


@dataclass(frozen=True, slots=True)
class DepositQuote:
    """Deposit rate with explicit money-market date and accrual conventions."""
    quote_id: str
    rate: float
    tenor: str
    settlement_days: int
    calendar: str
    convention: str
    end_of_month: bool
    day_count: str

    def __post_init__(self):
        _quote_fields(self)
        day_counter(self.day_count)


_FREQUENCIES = {
    "1Y": ql.Annual, "6M": ql.Semiannual, "3M": ql.Quarterly, "1M": ql.Monthly,
}


@dataclass(frozen=True, slots=True)
class SwapRateQuote:
    """Spot-start vanilla term-IBOR par rate, with explicit helper conventions."""
    quote_id: str
    rate: float
    tenor: str
    settlement_days: int
    calendar: str
    convention: str
    end_of_month: bool
    fixed_tenor: str
    fixed_day_count: str
    index_name: str
    float_convention: str

    def __post_init__(self):
        _quote_fields(self)
        fixed = _text(self.fixed_tenor, "fixed helper tenor").upper()
        if fixed not in _FREQUENCIES:
            raise ValueError("supported fixed helper tenors are 1Y, 6M, 3M and 1M")
        object.__setattr__(self, "fixed_tenor", fixed)
        day_counter(self.fixed_day_count)
        _convention(self.float_convention)
        resolved = resolve_index(self.index_name)
        if resolved.overnight:
            raise ValueError("swap rate helper requires a named term IBOR index")
        object.__setattr__(self, "index_name", resolved.name)


@dataclass(frozen=True, slots=True)
class NativeCurveRecipe:
    """Log-linear discount bootstrap with explicit quote and dependency identity.

    A discount_curve_id, if supplied, selects an already built same-currency
    discount curve for swap helper pricing (dual-curve projection bootstrap).
    Otherwise swaps discount on the curve under construction.
    """
    curve_id: str
    currency: str
    quotes: tuple[DepositQuote | SwapRateQuote, ...]
    day_count: str = "ACT/365F"
    discount_curve_id: str | None = None
    extrapolate: bool = False
    use_at_par_coupons: bool = False

    def __post_init__(self):
        object.__setattr__(self, "curve_id", _text(self.curve_id, "curve_id"))
        object.__setattr__(self, "currency", _currency(self.currency, "currency"))
        rows = tuple(self.quotes)
        if (not rows or any(not isinstance(row, (DepositQuote, SwapRateQuote)) for row in rows)
                or len({row.quote_id for row in rows}) != len(rows)):
            raise ValueError("curve recipe requires unique typed deposit or swap quotes")
        if any(isinstance(row, SwapRateQuote)
               and resolve_index(row.index_name).currency != self.currency for row in rows):
            raise ValueError("swap helper index currency differs from curve currency")
        if self.discount_curve_id is not None:
            dep = _text(self.discount_curve_id, "helper discount curve ID")
            if dep == self.curve_id or not any(isinstance(row, SwapRateQuote) for row in rows):
                raise ValueError("external discount dependency requires swap helpers and a distinct curve")
            object.__setattr__(self, "discount_curve_id", dep)
        if day_counter(self.day_count).name() not in {"Actual/360", "Actual/365 (Fixed)"}:
            raise ValueError("native curve recipe day count must be ACT/360 or ACT/365F")
        if type(self.extrapolate) is not bool or type(self.use_at_par_coupons) is not bool:
            raise ValueError("recipe extrapolation and coupon settings must be bool")
        object.__setattr__(self, "quotes", rows)


def native_curve_recipe_provenance(
    asof: date, recipe: NativeCurveRecipe, discount_dependency_identity: str | None,
) -> str:
    """Historical primal source receipt; not an authentication of mutable nodes."""
    identity = sha256(repr((asof, recipe, discount_dependency_identity)).encode()).hexdigest()
    return f"native-quotes:{identity}"


@dataclass(frozen=True, slots=True)
class NativeCurveCalibration:
    curve_id: str
    source_identity: str
    pillars: tuple[HelperPillar, ...]
    dependency_identity: str | None


__all__ = ["DepositQuote", "SwapRateQuote", "NativeCurveRecipe", "NativeCurveCalibration",
           "native_curve_recipe_provenance"]
