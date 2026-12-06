"""Compile resolved swaption market observations into dated model targets.

This module has no source-file or market-configuration knowledge. Source
adapters resolve quote identifiers, volatility surfaces, dates and conventions
into immutable inputs before calling these routines.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from math import isfinite, sqrt
from typing import Literal, Sequence

import QuantLib as ql

from ingot.calibration.lgm.swaption import (
    DateDiscountCurve,
    bachelier_price,
    compile_instrument,
    normal_vol_from_price,
)
from ingot.calibration.lgm.types import (
    SwaptionConvention,
    SwaptionInstrument,
    SwaptionQuote,
)


@dataclass(frozen=True, slots=True)
class SwaptionMarketQuote:
    """A resolved quote observation before instrument compilation."""

    quote: SwaptionQuote
    volatility_type: Literal["normal", "lognormal"]
    volatility: float

    def __post_init__(self) -> None:
        if not isinstance(self.quote, SwaptionQuote):
            raise TypeError("a resolved SwaptionQuote is required")
        if self.volatility_type not in {"normal", "lognormal"}:
            raise ValueError("volatility_type must be normal or lognormal")
        if not isfinite(self.volatility) or self.volatility < 0:
            raise ValueError("market volatility must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SwaptionMarketTarget:
    """One compiled instrument and its independently evaluated market price."""

    instrument: SwaptionInstrument
    volatility_type: Literal["normal", "lognormal"]
    volatility: float
    target_price: float

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, SwaptionInstrument):
            raise TypeError("a compiled SwaptionInstrument is required")
        if self.volatility_type not in {"normal", "lognormal"}:
            raise ValueError("volatility_type must be normal or lognormal")
        if (not isfinite(self.volatility) or self.volatility < 0
                or not isfinite(self.target_price) or self.target_price < 0
                or abs(self.instrument.target_price - self.target_price) > 1e-12):
            raise ValueError("market target fields do not match the compiled instrument")


@dataclass(frozen=True, slots=True)
class SwaptionMarketBasket:
    """Ordered, resolved swaption targets used by a calibration request."""

    targets: tuple[SwaptionMarketTarget, ...]

    def __post_init__(self) -> None:
        if not self.targets or any(not isinstance(x, SwaptionMarketTarget) for x in self.targets):
            raise ValueError("a non-empty resolved swaption target basket is required")
        instruments = tuple(x.instrument for x in self.targets)
        if len({x.quote.quote_id for x in instruments}) != len(instruments):
            raise ValueError("swaption target quote identifiers must be unique")
        if len({(x.asof, x.convention.profile.currency) for x in instruments}) != 1:
            raise ValueError("one calibration basket must share an asof and currency")

    @property
    def instruments(self) -> tuple[SwaptionInstrument, ...]:
        return tuple(target.instrument for target in self.targets)


def compile_swaption_market_quote(
    market_quote: SwaptionMarketQuote,
    asof: date,
    discount_curve: DateDiscountCurve,
    convention: SwaptionConvention,
    *,
    projection_curve: DateDiscountCurve | None = None,
) -> SwaptionMarketTarget:
    """Compile a typed market observation and price it using its vol type."""
    quote = market_quote.quote
    provisional = compile_instrument(
        replace(quote, normal_volatility=0.0), asof, discount_curve, convention,
        projection_curve=projection_curve,
    )
    strike = provisional.forward if quote.strike is None else quote.strike
    expiry = provisional.quote_expiry_time
    if expiry <= 0.0:
        raise ValueError("market quote volatility expiry must be positive")
    if market_quote.volatility_type == "normal":
        target_price = bachelier_price(
            provisional.forward, strike, market_quote.volatility, expiry,
            provisional.annuity, quote.payer,
        )
    else:
        if provisional.forward <= 0.0 or strike <= 0.0:
            raise ValueError("lognormal volatility requires positive forward and strike")
        option_type = ql.Option.Call if quote.payer else ql.Option.Put
        target_price = float(ql.blackFormula(
            option_type, strike, provisional.forward,
            market_quote.volatility * sqrt(expiry), provisional.annuity,
        ))
    if not isfinite(target_price) or target_price < 0.0:
        raise ArithmeticError("market quote produced an invalid target price")
    normal_equivalent = normal_vol_from_price(
        target_price, provisional.forward, strike, expiry,
        provisional.annuity, quote.payer,
    )
    compiled = compile_instrument(
        replace(quote, normal_volatility=normal_equivalent), asof,
        discount_curve, convention, projection_curve=projection_curve,
    )
    if abs(compiled.target_price - target_price) > 1e-12:
        raise ArithmeticError("normal-equivalent target does not reprice the market premium")
    return SwaptionMarketTarget(
        compiled, market_quote.volatility_type,
        market_quote.volatility, float(target_price),
    )


def compile_swaption_market_basket(
    market_quotes: Sequence[SwaptionMarketQuote],
    asof: date,
    discount_curve: DateDiscountCurve,
    conventions: SwaptionConvention | Sequence[SwaptionConvention],
    *,
    projection_curve: DateDiscountCurve | None = None,
) -> SwaptionMarketBasket:
    """Compile an explicitly ordered basket with one or per-quote conventions."""
    quotes = tuple(market_quotes)
    if not quotes:
        raise ValueError("a non-empty explicit swaption market basket is required")
    if isinstance(conventions, SwaptionConvention):
        selected = (conventions,) * len(quotes)
    else:
        selected = tuple(conventions)
    if len(selected) != len(quotes):
        raise ValueError("basket convention count must match quote count")
    targets = tuple(
        compile_swaption_market_quote(quote, asof, discount_curve, convention,
                                      projection_curve=projection_curve)
        for quote, convention in zip(quotes, selected, strict=True)
    )
    return SwaptionMarketBasket(targets)


__all__ = [
    "SwaptionMarketBasket", "SwaptionMarketQuote", "SwaptionMarketTarget",
    "compile_swaption_market_basket", "compile_swaption_market_quote",
]
