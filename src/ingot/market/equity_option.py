"""Source-independent selected equity option quotes and curve-role bindings.

A caller or source adapter selects a Black volatility point for the contractual
expiry and strike. This layer does not interpolate or calibrate an equity
volatility surface, infer dividends from rates, or convert currencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from math import isfinite, sqrt

import QuantLib as ql

from ingot.conventions.daycounts import day_counter, year_fraction
from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes


@dataclass(frozen=True, slots=True)
class EquitySpotQuote:
    """Strictly positive equity spot in the underlying's named currency."""

    quote_id: str
    underlying_id: str
    currency: str
    asof: date
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "quote_id", _text(self.quote_id, "spot quote ID"))
        object.__setattr__(self, "underlying_id", _text(self.underlying_id, "underlying ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "spot currency"))
        _date(self.asof, "spot date")
        _positive(self.value, "equity spot")
        object.__setattr__(self, "value", float(self.value))


@dataclass(frozen=True, slots=True)
class EquityBlackVolatilityPoint:
    """An explicitly selected unshifted lognormal surface point.

    Volatility is annualised, in decimal units, on its own named day count.
    The point binds exactly one expiry and strike to a market date and
    underlying; volatility smile construction belongs to a surface adapter.
    """

    quote_id: str
    underlying_id: str
    currency: str
    asof: date
    expiry: date
    strike: float
    volatility: float
    day_count: str
    volatility_type: str = "Lognormal"

    def __post_init__(self) -> None:
        object.__setattr__(self, "quote_id", _text(self.quote_id, "volatility quote ID"))
        object.__setattr__(self, "underlying_id", _text(self.underlying_id, "underlying ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "volatility currency"))
        _date(self.asof, "volatility asof")
        _date(self.expiry, "volatility expiry")
        if self.expiry <= self.asof:
            raise UnsupportedInputError("equity volatility requires an expiry after asof")
        _positive(self.strike, "volatility strike")
        _finite(self.volatility, "annualised volatility")
        if self.volatility < 0:
            raise ValueError("annualised volatility must be nonnegative")
        clock = _text(self.day_count, "volatility day count")
        day_counter(clock)  # Validate using the shared convention registry.
        if _text(self.volatility_type, "volatility_type").casefold() != "lognormal":
            raise UnsupportedInputError("equity option pricing requires unshifted lognormal volatility")
        object.__setattr__(self, "strike", float(self.strike))
        object.__setattr__(self, "volatility", float(self.volatility))
        object.__setattr__(self, "day_count", clock)
        object.__setattr__(self, "volatility_type", "Lognormal")


@dataclass(frozen=True, slots=True)
class ResolvedEquityOptionMarket:
    """Immutable scalar market state and identities used by the Black kernel."""

    configuration_id: str
    provenance: str
    model: str
    spot: EquitySpotQuote
    volatility: EquityBlackVolatilityPoint
    discount_curve_id: str
    discount_source_identity: str
    dividend_curve_id: str
    dividend_source_identity: str
    discount_factor: float
    dividend_discount_factor: float
    forward: float
    volatility_time: float
    stddev: float
    source_identity: str
    forecast_curve_id: str
    forecast_source_identity: str
    forecast_discount_factor: float


def equity_discount_factor(curve: DatedCurve, expiry: date) -> float:
    """Evaluate dated discount nodes without constructing any mutable handles."""
    if expiry > curve.knots[-1][0] and not curve.extrapolate:
        raise UnsupportedInputError(f"expiry exceeds selected curve {curve.curve_id!r} horizon")
    dates, values = zip(*curve.knots)
    term_structure = DiscountCurveNodes(dates, values).to_quantlib(
        day_counter(curve.day_count), extrapolate=curve.extrapolate)
    value = float(term_structure.discount(ql.Date.from_date(expiry)))
    _positive(value, f"discount factor of {curve.curve_id}")
    return value


def equity_forward_level(spot: float, dividend_df: float, forecast_df: float) -> float:
    """Cash-and-carry forward; payment discounting is a separate role."""
    _positive(spot, "equity spot")
    _positive(dividend_df, "equity dividend discount")
    _positive(forecast_df, "equity forecast discount")
    forward = spot * dividend_df / forecast_df
    if not isfinite(forward) or forward <= 0:
        raise ValueError("equity forward must be positive and finite")
    return forward


@dataclass(frozen=True, slots=True)
class EquityOptionMarket:
    """Explicit market selection for one unquantoed European equity option.

    The dividend curve provides the prepaid-forward factor, while the discount
    curve provides the payment discount. Their clocks and content identities
    remain distinct even if their economic values happen to coincide.
    """

    configuration_id: str
    spot: EquitySpotQuote
    discount_curve: DatedCurve
    dividend_curve: DatedCurve
    volatility: EquityBlackVolatilityPoint
    provenance: str
    model: str = "BlackScholesMerton"
    # None deliberately means the original explicit single funding-curve
    # contract. Source adapters with separate carry use the named override.
    forecast_curve: DatedCurve | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration_id", _text(
            self.configuration_id, "market configuration ID"))
        object.__setattr__(self, "provenance", _text(self.provenance, "market provenance"))
        if _text(self.model, "model").casefold() != "blackscholesmerton":
            raise UnsupportedInputError("equity option pricing requires BlackScholesMerton")
        object.__setattr__(self, "model", "BlackScholesMerton")
        if not isinstance(self.spot, EquitySpotQuote):
            raise TypeError("equity market requires an explicit spot quote")
        if not isinstance(self.volatility, EquityBlackVolatilityPoint):
            raise TypeError("equity market requires an explicit Black volatility point")
        if (self.volatility.underlying_id != self.spot.underlying_id
                or self.volatility.currency != self.spot.currency
                or self.volatility.asof != self.spot.asof):
            raise ValueError("equity spot and volatility identities must match")
        if self.spot.quote_id == self.volatility.quote_id:
            raise ValueError("equity spot and volatility quote IDs must be distinct")
        forecast = self.discount_curve if self.forecast_curve is None else self.forecast_curve
        for role, curve in (("discount", self.discount_curve), ("dividend", self.dividend_curve),
                            ("forecast", forecast)):
            if not isinstance(curve, DatedCurve):
                raise TypeError(f"equity market requires a typed {role} curve")
            if curve.currency != self.spot.currency:
                raise ValueError(f"selected {role} curve currency differs from the equity currency")
            if curve.knots[0][0] != self.spot.asof:
                raise ValueError(f"selected {role} curve must start on equity market asof")
        if self.discount_curve.curve_id == self.dividend_curve.curve_id or forecast.curve_id == self.dividend_curve.curve_id:
            raise ValueError("funding and dividend curve role IDs must be distinct")
        if forecast.curve_id == self.discount_curve.curve_id and forecast != self.discount_curve:
            raise ValueError("equal funding curve IDs must identify identical content")

    @property
    def asof(self) -> date:
        return self.spot.asof

    @property
    def currency(self) -> str:
        return self.spot.currency

    @property
    def underlying_id(self) -> str:
        return self.spot.underlying_id

    def resolve(
        self, *, underlying_id: str, currency: str, expiry: date, strike: float,
    ) -> ResolvedEquityOptionMarket:
        """Resolve precisely the market selected for this expiry and strike."""
        _date(expiry, "option expiry")
        _positive(strike, "option strike")
        if (_text(underlying_id, "underlying ID") != self.underlying_id
                or _currency(currency, "option currency") != self.currency):
            raise ValueError("equity market identity differs from the option")
        if expiry <= self.asof:
            raise UnsupportedInputError(
                "expired or expiry-day equity options require an explicit settlement observation")
        if expiry != self.volatility.expiry or strike != self.volatility.strike:
            raise ValueError("selected volatility point must match option expiry and strike")

        discount = equity_discount_factor(self.discount_curve, expiry)
        dividend = equity_discount_factor(self.dividend_curve, expiry)
        forecast_curve = self.discount_curve if self.forecast_curve is None else self.forecast_curve
        forecast = equity_discount_factor(forecast_curve, expiry)
        # The equity forecast curve supplies carry; the payment discount
        # discounts the Black payoff independently (ORE's engine contract).
        forward = equity_forward_level(self.spot.value, dividend, forecast)
        time = year_fraction(self.volatility.day_count, self.asof, expiry)
        _positive(time, "volatility time to expiry")
        stddev = self.volatility.volatility * sqrt(time)
        if not isfinite(stddev):
            raise ValueError("equity standard deviation must remain finite")
        discount_ref = self.discount_curve.resolve(self.asof)
        dividend_ref = self.dividend_curve.resolve(self.asof)
        forecast_ref = forecast_curve.resolve(self.asof)
        payload = (
            self.configuration_id, self.provenance, self.model,
            self.underlying_id, self.currency, self.asof.isoformat(),
            self.spot.quote_id, self.spot.value,
            discount_ref.source_id, discount_ref.source_identity,
            dividend_ref.source_id, dividend_ref.source_identity,
            forecast_ref.source_id, forecast_ref.source_identity,
            self.volatility.quote_id, expiry.isoformat(), float(strike),
            self.volatility.volatility_type, self.volatility.volatility,
            day_counter(self.volatility.day_count).name(),
        )
        identity = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        return ResolvedEquityOptionMarket(
            self.configuration_id, self.provenance, self.model, self.spot,
            self.volatility, self.discount_curve.curve_id, discount_ref.source_identity,
            self.dividend_curve.curve_id, dividend_ref.source_identity, discount,
            dividend, forward, time, stddev, identity,
            forecast_curve.curve_id, forecast_ref.source_identity, forecast,
        )
