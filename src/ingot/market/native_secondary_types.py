"""Source-independent typed secondary curve recipes; no live QL handles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import QuantLib as ql

from ingot.cashflows.schedules import _calendar, _convention, _ql_date
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _currency, _date, _finite, _text
from ingot.market_builders.bma_ratio_instruments import BmaLegTerms


def _identity_fields(value) -> None:
    for field in ("curve_id", "provenance"):
        object.__setattr__(value, field, _text(getattr(value, field), field))
    object.__setattr__(value, "currency", _currency(value.currency, "curve currency"))


def _period(value, field):
    name = _text(value, field).upper()
    try:
        if ql.Period(name).length() <= 0:
            raise ValueError
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"{field} must be a positive period") from exc
    return name


def _nonnegative_integer(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")


def _bool(value, field):
    if type(value) is not bool:
        raise ValueError(f"{field} must be bool")


def _clock(name):
    key = day_counter(name).name()
    # Canonical serialization independent of alias spelling.
    return {"Actual/360": "A360", "Actual/365 (Fixed)": "A365F"}.get(key, key)


@dataclass(frozen=True, slots=True)
class FlatCurve:
    """Continuous flat rate with explicitly anchored numeric clock and horizon."""

    curve_id: str
    currency: str
    rate: float
    anchor_date: date
    end_date: date
    day_count: str
    extrapolate: bool
    provenance: str

    def __post_init__(self):
        _identity_fields(self)
        _finite(self.rate, "continuous flat zero rate")
        _date(self.anchor_date, "flat anchor")
        _date(self.end_date, "flat end")
        if (self.end_date <= self.anchor_date
                or day_counter(self.day_count).yearFraction(
                    _ql_date(self.anchor_date), _ql_date(self.end_date)) <= 0):
            raise ValueError("flat curve horizon must follow its anchor on the selected clock")
        _bool(self.extrapolate, "flat extrapolation")
        # Validate supported counter but keep caller's exact source token.
        day_counter(self.day_count)


@dataclass(frozen=True, slots=True)
class DiscountRatioRecipe:
    """ORE DiscountRatio: base(t) * numerator(t) / denominator(t).

    The base and denominator have the collateral-reference currency;
    numerator has the output currency. Same-currency special cases are
    valid, but neither cross-currency role is inferred from its curve ID.
    """

    curve_id: str
    currency: str
    base_curve_id: str
    numerator_curve_id: str
    denominator_curve_id: str
    provenance: str

    def __post_init__(self):
        _identity_fields(self)
        for field in ("base_curve_id", "numerator_curve_id", "denominator_curve_id"):
            dependency = _text(getattr(self, field), field)
            if dependency == self.curve_id:
                raise ValueError("DiscountRatio cannot depend on itself")
            object.__setattr__(self, field, dependency)


@dataclass(frozen=True, slots=True)
class NativeBmaRatioQuote:
    """Source BMA coupon period, swap maturity and dimensionless par ratio."""

    quote_id: str
    bma_period: str
    tenor: str
    ratio: float

    def __post_init__(self):
        object.__setattr__(self, "quote_id", _text(self.quote_id, "BMA quote ID"))
        for field in ("bma_period", "tenor"):
            object.__setattr__(self, field, _period(getattr(self, field), field))
        _finite(self.ratio, "BMA ratio")
        if self.ratio == 0.:
            raise ValueError("BMA calibration ratio cannot be zero")


@dataclass(frozen=True, slots=True)
class NativeBmaPaymentTerms:
    """Explicit extended ORE helper settlement information; strings, not QL handles."""

    bma_payment_calendar: str
    bma_payment_convention: str
    bma_payment_lag: int
    index_payment_calendar: str
    index_payment_convention: str
    index_payment_lag: int
    overnight_lockout_days: int = 0

    def __post_init__(self):
        # Validate through the same term compiler used by the existing kernel.
        self._resolve()

    def _resolve(self):
        return BmaLegTerms(
            bma_payment_calendar=_calendar(self.bma_payment_calendar),
            bma_payment_convention=_convention(self.bma_payment_convention),
            bma_payment_lag=self.bma_payment_lag,
            index_payment_calendar=_calendar(self.index_payment_calendar),
            index_payment_convention=_convention(self.index_payment_convention),
            index_payment_lag=self.index_payment_lag,
            overnight_lockout_days=self.overnight_lockout_days,
        )


@dataclass(frozen=True, slots=True)
class BmaRatioRecipe:
    """SIFMA forwarding curve from ratio quotes and explicit funding/reference curves.

    The BMA cashflow convention remains the native instrument's actual
    currency (currently USD); separate same-currency projection and discount
    dependencies are authoritative. Payment terms select the extended helper;
    None selects native legacy term-index defaults only.
    """

    curve_id: str
    currency: str
    quotes: tuple[NativeBmaRatioQuote, ...]
    discount_curve_id: str
    projection_curve_id: str
    index_name: str
    bma_index_name: str
    bma_settlement_days: int
    index_settlement_days: int
    index_payment_period: str
    bma_schedule_convention: str
    payment_terms: NativeBmaPaymentTerms | None
    use_at_par_coupons: bool
    extrapolate: bool
    provenance: str

    def __post_init__(self):
        _identity_fields(self)
        for field in ("discount_curve_id", "projection_curve_id"):
            dependency = _text(getattr(self, field), field)
            if dependency == self.curve_id:
                raise ValueError("BMA curve cannot depend on itself")
            object.__setattr__(self, field, dependency)
        reference = resolve_index(self.index_name)
        native_currency = ql.BMAIndex().currency().code()
        if self.currency != native_currency or reference.currency != self.currency:
            raise ValueError("BMA ratio and reference index must use native BMA currency")
        object.__setattr__(self, "index_name", reference.name)
        bma_name = _text(self.bma_index_name, "BMA index ID", upper=True)
        if bma_name != f"{native_currency}-SIFMA":
            raise ValueError("only the native SIFMA BMA index convention is represented")
        object.__setattr__(self, "bma_index_name", bma_name)
        rows = tuple(self.quotes)
        if (not rows or any(type(row) is not NativeBmaRatioQuote for row in rows)
                or len({row.quote_id for row in rows}) != len(rows)):
            raise ValueError("BMA recipe requires unique typed source ratio quotes")
        object.__setattr__(self, "quotes", rows)
        for field in ("bma_settlement_days", "index_settlement_days"):
            _nonnegative_integer(getattr(self, field), field)
        object.__setattr__(self, "index_payment_period", _period(
            self.index_payment_period, "reference payment period"))
        _convention(self.bma_schedule_convention)
        if self.payment_terms is not None and type(self.payment_terms) is not NativeBmaPaymentTerms:
            raise TypeError("BMA payment terms require NativeBmaPaymentTerms")
        if reference.overnight and self.payment_terms is None:
            raise ValueError("overnight BMA helper requires explicit payment and lockout terms")
        if (not reference.overnight and self.payment_terms is not None
                and self.payment_terms.overnight_lockout_days):
            raise ValueError("BMA overnight lockout requires an overnight reference index")
        _bool(self.use_at_par_coupons, "BMA at-par coupon policy")
        _bool(self.extrapolate, "BMA extrapolation")

    @property
    def day_count(self) -> str:
        """The existing native SIFMA ratio bootstrap has an ACT/365F clock."""
        return "A365F"


SecondaryRecipe = FlatCurve | DiscountRatioRecipe | BmaRatioRecipe


def secondary_dependencies(recipe: SecondaryRecipe) -> tuple[str, ...]:
    """Ordered unique dependency IDs; the recipe itself retains role orientation."""
    if type(recipe) is FlatCurve:
        return ()
    if type(recipe) is DiscountRatioRecipe:
        return tuple(dict.fromkeys((recipe.base_curve_id, recipe.numerator_curve_id,
                                    recipe.denominator_curve_id)))
    if type(recipe) is BmaRatioRecipe:
        return tuple(dict.fromkeys((recipe.discount_curve_id, recipe.projection_curve_id)))
    raise TypeError("typed secondary curve recipe required")

__all__ = ["FlatCurve", "DiscountRatioRecipe", "NativeBmaRatioQuote", "NativeBmaPaymentTerms",
           "BmaRatioRecipe", "SecondaryRecipe", "secondary_dependencies"]
