"""Typed, source-file-free inputs for native yield-curve calibration.

Quotes carry explicit financial units and opaque caller-owned IDs. Segment
conventions reuse the same resolved terms as the ORE adapter; quote geometry
is supplied directly, never decoded from a market-data key.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import IndexOverrideSpec, resolve_index
from ingot.conventions.index_identity import canonical_index_declaration_id
from ingot.domain.validation import _currency, _finite, _positive, _text
from ingot.market.ql_conventions import _period
from ingot.market_builders.helper_pillars import HelperPillarPolicy
from ingot.market_types import (
    ResolvedAverageOisConventionSpec, ResolvedDepositConventionSpec,
    ResolvedFraConventionSpec, ResolvedFutureConventionSpec,
    ResolvedOisConventionSpec, ResolvedSwapConventionSpec,
)


def _tenor(value: str, label: str) -> str:
    value = _text(value, label).upper()
    if _period(value).length() <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def _days(value: int, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be nonnegative integer days")


@dataclass(frozen=True, slots=True)
class RateQuote:
    """Decimal annual rate (0.03 = 3%); tenor is contractual maturity.

    Deposits additionally need their explicit business-day start lag (or
    an explicit non-index convention lag); FRA tenor is the index tenor
    and forward_start_tenor is the separate start period. Swaps and OIS
    resolve the actual spot lag/index tenor from their selected convention.
    """

    quote_id: str
    tenor: str
    rate: float
    forward_start_days: int | None = None
    forward_start_tenor: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "quote_id", _text(self.quote_id, "rate quote ID"))
        object.__setattr__(self, "tenor", _tenor(self.tenor, "quote tenor"))
        _finite(self.rate, "rate quote")
        object.__setattr__(self, "rate", float(self.rate))
        if self.forward_start_days is not None:
            _days(self.forward_start_days, "deposit forward start")
        if self.forward_start_tenor is not None:
            start = _tenor(self.forward_start_tenor, "FRA forward start")
            if _period(start).units() not in {ql.Months, ql.Years}:
                raise ValueError("FRA forward start must be in months or years")
            object.__setattr__(self, "forward_start_tenor", start)
        if self.forward_start_days is not None and self.forward_start_tenor is not None:
            raise ValueError("rate quote cannot have both deposit and FRA start coordinates")

    @property
    def unit(self) -> str:
        return "decimal_rate"


@dataclass(frozen=True, slots=True)
class FuturePriceQuote:
    """Futures price points: 100.15 means −0.15% implied annual rate.

    Expiry month/year and contract kind are explicit; the segment convention
    supplies the exchange's date rule and reference index.
    """

    quote_id: str
    tenor: str
    price: float
    expiry_year: int
    expiry_month: int
    exchange_code: str
    overnight: bool

    def __post_init__(self):
        object.__setattr__(self, "quote_id", _text(self.quote_id, "future quote ID"))
        object.__setattr__(self, "tenor", _tenor(self.tenor, "future tenor"))
        object.__setattr__(self, "exchange_code", _text(self.exchange_code, "future exchange code"))
        _positive(self.price, "future price points")
        if (type(self.expiry_year) is not int or not 1901 <= self.expiry_year <= 2199
                or type(self.expiry_month) is not int or not 1 <= self.expiry_month <= 12
                or type(self.overnight) is not bool):
            raise ValueError("future requires a calendar expiry month/year and explicit instrument kind")
        if self.overnight and _period(self.tenor).units() not in {ql.Months, ql.Years}:
            raise ValueError("overnight future tenor must be in months or years")
        object.__setattr__(self, "price", float(self.price))

    @property
    def unit(self) -> str:
        return "price_points"


@dataclass(frozen=True, slots=True)
class AverageOisQuote:
    """Two independent decimal-rate components of one average OIS helper."""

    tenor: str
    rate_quote_id: str
    rate: float
    spread_quote_id: str
    spread: float

    def __post_init__(self):
        object.__setattr__(self, "tenor", _tenor(self.tenor, "Average OIS tenor"))
        for name in ("rate_quote_id", "spread_quote_id"):
            object.__setattr__(self, name, _text(getattr(self, name), "Average OIS quote ID"))
        if self.rate_quote_id == self.spread_quote_id:
            raise ValueError("Average OIS rate and spread require distinct source IDs")
        _finite(self.rate, "Average OIS rate")
        _finite(self.spread, "Average OIS spread")
        object.__setattr__(self, "rate", float(self.rate))
        object.__setattr__(self, "spread", float(self.spread))

    @property
    def unit(self) -> str:
        return "decimal_rate"


def _segment_rows(segment, convention_type, quote_type) -> None:
    if not isinstance(segment.convention, convention_type):
        raise TypeError(f"{type(segment).__name__} requires {convention_type.__name__}")
    _text(segment.convention.identifier, "helper convention ID")
    rows = tuple(segment.quotes)
    if not rows or any(not isinstance(row, quote_type) for row in rows):
        raise TypeError(f"{type(segment).__name__} requires nonempty typed {quote_type.__name__} quotes")
    if not isinstance(segment.pillar_policy, HelperPillarPolicy):
        raise TypeError("typed helper pillar policy required")
    object.__setattr__(segment, "quotes", rows)


@dataclass(frozen=True, slots=True)
class DepositSegment:
    convention: ResolvedDepositConventionSpec
    quotes: tuple[RateQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedDepositConventionSpec, RateQuote)
        terms = self.convention
        if type(terms.index_based) is not bool:
            raise ValueError("deposit index-based flag must be explicit")
        if terms.index_based:
            _text(terms.index_name, "deposit index")
            if any(value is not None for value in (terms.calendar, terms.business_day_convention,
                    terms.end_of_month, terms.day_counter, terms.settlement_days)):
                raise ValueError("index-based deposit cannot also specify non-index conventions")
        else:
            if terms.index_name is not None or type(terms.end_of_month) is not bool:
                raise ValueError("non-index deposit requires explicit date conventions, not an index")
            if terms.settlement_days is not None:
                _days(terms.settlement_days, "deposit convention settlement")
        for quote in self.quotes:
            if quote.forward_start_tenor is not None:
                raise ValueError("deposit cannot have a FRA start tenor")
            if quote.forward_start_days is None and terms.settlement_days is None:
                raise ValueError("deposit requires explicit business-day start lag")
            if (quote.forward_start_days is not None and terms.settlement_days is not None
                    and quote.forward_start_days != terms.settlement_days):
                raise ValueError("deposit quote and convention settlement lags disagree")


@dataclass(frozen=True, slots=True)
class OisSegment:
    convention: ResolvedOisConventionSpec
    quotes: tuple[RateQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedOisConventionSpec, RateQuote)
        _spot_quotes(self.quotes)
        terms = self.convention
        for name in ("index_name", "payment_frequency", "payment_convention",
                     "fixed_convention", "fixed_day_counter", "rule"):
            _text(getattr(terms, name), f"OIS {name}")
        for name in ("fixed_calendar", "payment_calendar"):
            if getattr(terms, name) is not None:
                _text(getattr(terms, name), f"OIS {name}")
        if type(terms.end_of_month) is not bool:
            raise ValueError("OIS end_of_month must be boolean")
        # The standard ORE/QL helper does not apply the parsed cutoff field.
        if type(self.convention.rate_cutoff) is not int or self.convention.rate_cutoff != 0:
            raise ValueError("ordinary compounded OIS helper does not support rate cutoff; use Average OIS when appropriate")


@dataclass(frozen=True, slots=True)
class TermSwapSegment:
    convention: ResolvedSwapConventionSpec
    quotes: tuple[RateQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedSwapConventionSpec, RateQuote)
        _spot_quotes(self.quotes)
        terms = self.convention
        for name in ("index_name", "fixed_frequency", "fixed_day_counter"):
            _text(getattr(terms, name), f"term swap {name}")
        for name in ("fixed_calendar", "fixed_convention", "float_frequency"):
            if getattr(terms, name) is not None:
                _text(getattr(terms, name), f"term swap {name}")
        if (terms.subperiod_coupon_type not in {"Averaging", "Compounding"}
                or (terms.float_frequency is None and terms.subperiod_coupon_type != "Compounding")):
            raise ValueError("explicit averaging/compounding requires the selected subperiod float frequency")


@dataclass(frozen=True, slots=True)
class FraSegment:
    convention: ResolvedFraConventionSpec
    quotes: tuple[RateQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedFraConventionSpec, RateQuote)
        _text(self.convention.index_name, "FRA index name")
        if any(quote.forward_start_tenor is None or quote.forward_start_days is not None
               for quote in self.quotes):
            raise ValueError("FRA requires its explicit start tenor and index tenor")


def _spot_quotes(quotes):
    if any(q.forward_start_days is not None or q.forward_start_tenor is not None for q in quotes):
        raise ValueError("spot-start helper dates come from its named convention, not quote start coordinates")


@dataclass(frozen=True, slots=True)
class FuturesSegment:
    convention: ResolvedFutureConventionSpec
    quotes: tuple[FuturePriceQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedFutureConventionSpec, FuturePriceQuote)


@dataclass(frozen=True, slots=True)
class AverageOisSegment:
    convention: ResolvedAverageOisConventionSpec
    quotes: tuple[AverageOisQuote, ...]
    pillar_policy: HelperPillarPolicy = HelperPillarPolicy()

    def __post_init__(self):
        _segment_rows(self, ResolvedAverageOisConventionSpec, AverageOisQuote)
        for name in ("index_name", "fixed_tenor", "fixed_day_counter", "fixed_calendar",
                     "fixed_convention", "fixed_payment_convention", "on_tenor"):
            _text(getattr(self.convention, name), f"Average OIS {name}")
        # Native Average OIS uses fixed_tenor, not the separately parsed
        # legacy FixedFrequency field. Never pretend a new frequency applies.
        if self.convention.fixed_frequency != "Annual":
            raise ValueError("Average OIS uses fixed_tenor; fixed_frequency is not an applied override")


YieldCurveSegment = DepositSegment | OisSegment | TermSwapSegment | FraSegment | FuturesSegment | AverageOisSegment
_SEGMENT_TYPES = (DepositSegment, OisSegment, TermSwapSegment, FraSegment, FuturesSegment, AverageOisSegment)


def _quote_ids_units(segment):
    for quote in segment.quotes:
        if isinstance(quote, AverageOisQuote):
            yield quote.rate_quote_id, quote.unit
            yield quote.spread_quote_id, quote.unit
        else:
            yield quote.quote_id, quote.unit


@dataclass(frozen=True, slots=True)
class YieldCurveRecipe:
    """Own projection, log-linear discount nodes and explicit discount role.

    Omit discount_curve_id to solve a self-discounting curve. An external
    discount dependency is allowed only for a swap-bearing curve. No quote
    parser, fabricated source key, or default currency/index is involved.
    """

    curve_id: str
    currency: str
    segments: tuple[YieldCurveSegment, ...]
    day_count: str = "ACT/365F"
    discount_curve_id: str | None = None
    extrapolate: bool = False
    use_at_par_coupons: bool = True
    index_overrides: Mapping[str, IndexOverrideSpec] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "curve_id", _text(self.curve_id, "yield curve ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "yield curve currency"))
        rows = tuple(self.segments)
        if not rows or any(not isinstance(row, _SEGMENT_TYPES) for row in rows):
            raise TypeError("yield recipe requires explicit typed segments")
        identities = tuple(pair[0] for segment in rows for pair in _quote_ids_units(segment))
        if len(identities) != len(set(identities)):
            raise ValueError("yield curve recipe quote IDs must be unique, including composite components")
        clock = {"Actual/360": "A360", "Actual/365 (Fixed)": "A365F"}.get(day_counter(self.day_count).name())
        if clock is None:
            raise ValueError("native dated yield curve day count must be ACT/360 or ACT/365F")
        if type(self.extrapolate) is not bool or type(self.use_at_par_coupons) is not bool:
            raise ValueError("yield recipe extrapolation and coupon settings must be bool")
        if self.discount_curve_id is not None:
            discount_id = _text(self.discount_curve_id, "discount dependency ID")
            if discount_id == self.curve_id:
                raise ValueError("omit discount dependency for self-discounting yield curve")
            if not any(isinstance(s, (OisSegment, TermSwapSegment, AverageOisSegment)) for s in rows):
                raise ValueError("external discount dependency requires swap-bearing yield curve")
            object.__setattr__(self, "discount_curve_id", discount_id)
        if not isinstance(self.index_overrides, Mapping):
            raise TypeError("index overrides must be a mapping of canonical index IDs")
        overrides = {}
        for key, override in self.index_overrides.items():
            if not isinstance(override, IndexOverrideSpec):
                raise TypeError("typed index override required")
            canonical = resolve_index(canonical_index_declaration_id(key), override=override)
            if canonical.name != override.identifier or canonical.currency != self.currency or canonical.name in overrides:
                raise ValueError("index override does not match a unique recipe index/currency")
            overrides[canonical.name] = override
        object.__setattr__(self, "segments", rows)
        object.__setattr__(self, "day_count", clock)
        object.__setattr__(self, "index_overrides", MappingProxyType(dict(sorted(overrides.items()))))

    @property
    def quote_units(self) -> tuple[tuple[str, str], ...]:
        return tuple(pair for segment in self.segments for pair in _quote_ids_units(segment))

    @property
    def dependencies(self) -> tuple[str, ...]:
        return () if self.discount_curve_id is None else (self.discount_curve_id,)


__all__ = ["YieldCurveRecipe", "YieldCurveSegment", "RateQuote", "FuturePriceQuote", "AverageOisQuote",
           "DepositSegment", "OisSegment", "TermSwapSegment", "FraSegment", "FuturesSegment", "AverageOisSegment",
           "HelperPillarPolicy", "ResolvedDepositConventionSpec", "ResolvedOisConventionSpec",
           "ResolvedSwapConventionSpec", "ResolvedFraConventionSpec", "ResolvedFutureConventionSpec",
           "ResolvedAverageOisConventionSpec", "IndexOverrideSpec"]
