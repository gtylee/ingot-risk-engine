"""Typed constant-coefficient market selection for the QL CRR convertible model.

QuantLib's Tsiveriotis-Fernandes lattice uses one risk-free rate for both
equity dynamics and risk-free discounting, plus a separate issuer credit
spread. It flattens rates at maturity. The bounded lane requires already
flat curves on one common clock, so an independent curve or intermediate
term structure is never silently ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from math import isclose, isfinite

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.domain.validation import _currency, _date, _finite, _text
from ingot.errors import UnsupportedInputError
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquitySpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes


@dataclass(frozen=True, slots=True)
class IssuerCreditSpreadQuote:
    """Selected security's flat annual decimal credit spread, not hazard rate."""

    quote_id: str
    security_id: str
    currency: str
    asof: date
    spread: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "quote_id", _text(self.quote_id, "issuer spread quote ID"))
        object.__setattr__(self, "security_id", _text(self.security_id, "security ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "issuer spread currency"))
        _date(self.asof, "issuer spread asof")
        _finite(self.spread, "issuer credit spread")
        if self.spread < 0.0:
            raise ValueError("issuer credit spread must be nonnegative")
        object.__setattr__(self, "spread", float(self.spread))


@dataclass(frozen=True, slots=True)
class ResolvedConvertibleMarket:
    """The actual constant coefficients and immutable input identities."""

    configuration_id: str
    provenance: str
    model: str
    spot: EquitySpotQuote
    volatility: EquityBlackVolatilityPoint
    issuer_spread: IssuerCreditSpreadQuote
    discount_curve_id: str
    discount_source_identity: str
    equity_risk_free_curve_id: str
    equity_risk_free_source_identity: str
    dividend_curve_id: str
    dividend_source_identity: str
    day_count: str
    risk_free_rate: float
    dividend_yield: float
    time_to_exercise: float
    source_identity: str


def _flat_rate(curve: DatedCurve, maturity: date) -> float:
    """Use existing dated interpolation, then verify constant zero rates.

    The tight absolute check is on a decimal continuous rate (not price).
    Every input knot must represent the same flat rate; a nonflat source
    cannot masquerade as a supported CRR market through maturity sampling.
    """
    if maturity > curve.knots[-1][0] and not curve.extrapolate:
        raise UnsupportedInputError(f"exercise exceeds selected curve {curve.curve_id!r} horizon")
    dates, values = zip(*curve.knots)
    dc = day_counter(curve.day_count)
    ts = DiscountCurveNodes(dates, values).to_quantlib(dc, extrapolate=curve.extrapolate)

    def zero(day: date) -> float:
        return float(ts.zeroRate(ql.Date.from_date(day), dc, ql.Continuous, ql.NoFrequency).rate())

    rate = zero(maturity)
    if not isfinite(rate) or any(not isclose(zero(day), rate, rel_tol=0., abs_tol=1e-12)
                                 for day in dates[1:]):
        raise UnsupportedInputError(
            f"CRR convertible requires an explicitly flat curve for {curve.curve_id!r}")
    return rate


@dataclass(frozen=True, slots=True)
class ConvertibleBondMarket:
    """Explicit source-bound coefficients for one unquantoed CRR convertible.

    Both discount and equity risk-free roles must select the exact same
    curve ID and content: the model has only one risk-free coefficient.
    Dividend yield is independently selected. The named Black volatility
    point at maturity is used as a constant model coefficient, not a smile
    or an inferred volatility at a different strike.
    """

    configuration_id: str
    spot: EquitySpotQuote
    discount_curve: DatedCurve
    equity_risk_free_curve: DatedCurve
    dividend_curve: DatedCurve
    volatility: EquityBlackVolatilityPoint
    issuer_spread: IssuerCreditSpreadQuote
    provenance: str
    model: str = "TsiveriotisFernandesCRR"

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration_id", _text(
            self.configuration_id, "market configuration ID"))
        object.__setattr__(self, "provenance", _text(self.provenance, "market provenance"))
        if _text(self.model, "model").casefold() != "tsiveriotisfernandescrr":
            raise UnsupportedInputError("convertible pricing requires TsiveriotisFernandesCRR")
        object.__setattr__(self, "model", "TsiveriotisFernandesCRR")
        if not isinstance(self.spot, EquitySpotQuote):
            raise TypeError("convertible market requires a typed equity spot quote")
        if not isinstance(self.volatility, EquityBlackVolatilityPoint):
            raise TypeError("convertible market requires a selected Black volatility point")
        if not isinstance(self.issuer_spread, IssuerCreditSpreadQuote):
            raise TypeError("convertible market requires a typed issuer spread quote")
        if (self.volatility.underlying_id != self.spot.underlying_id or
                self.volatility.currency != self.spot.currency or
                self.volatility.asof != self.spot.asof or
                self.issuer_spread.currency != self.spot.currency or
                self.issuer_spread.asof != self.spot.asof):
            raise ValueError("convertible equity and issuer market identities must match")
        if len({self.spot.quote_id, self.volatility.quote_id, self.issuer_spread.quote_id}) != 3:
            raise ValueError("convertible spot, volatility and issuer spread quote IDs must be distinct")
        if self.volatility.volatility <= 0.0:
            raise UnsupportedInputError("CRR convertible requires strictly positive volatility")
        for role, curve in (
            ("discount", self.discount_curve), ("equity risk-free", self.equity_risk_free_curve),
            ("dividend", self.dividend_curve),
        ):
            if not isinstance(curve, DatedCurve):
                raise TypeError(f"convertible market requires a typed {role} curve")
            if curve.currency != self.spot.currency:
                raise ValueError(f"convertible {role} curve currency must match equity currency")
            if curve.knots[0][0] != self.spot.asof:
                raise ValueError(f"convertible {role} curve must start on equity market asof")
        if self.discount_curve != self.equity_risk_free_curve:
            raise UnsupportedInputError(
                "CRR convertible has one risk-free curve; discount and equity roles must select the same curve")
        if self.dividend_curve.curve_id == self.discount_curve.curve_id:
            raise ValueError("convertible risk-free and dividend curve identities must be distinct")
        if len({day_counter(name).name() for name in (
                self.discount_curve.day_count, self.dividend_curve.day_count,
                self.volatility.day_count)}) != 1:
            raise UnsupportedInputError("CRR convertible rates, dividend and volatility must share one model clock")

    @property
    def asof(self) -> date:
        return self.spot.asof

    @property
    def currency(self) -> str:
        return self.spot.currency

    def resolve(
        self, *, security_id: str, underlying_id: str, currency: str,
        reference_curve_id: str, exercise_date: date,
    ) -> ResolvedConvertibleMarket:
        _date(exercise_date, "conversion exercise date")
        if (security_id != self.issuer_spread.security_id or
                underlying_id != self.spot.underlying_id or
                currency != self.currency):
            raise ValueError("convertible bond/issuer/equity identity differs from selected market")
        if reference_curve_id != self.discount_curve.curve_id:
            raise ValueError("convertible bond reference curve differs from selected discount role")
        if exercise_date <= self.asof:
            raise UnsupportedInputError("expired convertible requires actual settlement or conversion history")
        if exercise_date != self.volatility.expiry:
            raise ValueError("convertible volatility point must match exercise maturity")
        risk_free_rate = _flat_rate(self.discount_curve, exercise_date)
        dividend_yield = _flat_rate(self.dividend_curve, exercise_date)
        dc = day_counter(self.discount_curve.day_count)
        time = float(dc.yearFraction(ql.Date.from_date(self.asof), ql.Date.from_date(exercise_date)))
        if not isfinite(time) or time <= 0.0:
            raise ValueError("convertible time to exercise must be positive and finite")
        discount = self.discount_curve.resolve(self.asof)
        equity_risk_free = discount  # Exact identity/content equality was validated.
        dividend = self.dividend_curve.resolve(self.asof)
        payload = (
            self.configuration_id, self.provenance, self.model, self.asof.isoformat(),
            self.issuer_spread.security_id, self.spot.underlying_id, self.currency,
            self.spot.quote_id, self.spot.value, discount.source_id, discount.source_identity,
            equity_risk_free.source_id, equity_risk_free.source_identity,
            dividend.source_id, dividend.source_identity, self.volatility.quote_id,
            exercise_date.isoformat(), self.volatility.strike, self.volatility.volatility_type,
            self.volatility.volatility, dc.name(), self.issuer_spread.quote_id, self.issuer_spread.spread,
        )
        identity = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        return ResolvedConvertibleMarket(
            self.configuration_id, self.provenance, self.model, self.spot,
            self.volatility, self.issuer_spread,
            discount.source_id, discount.source_identity,
            equity_risk_free.source_id, equity_risk_free.source_identity,
            dividend.source_id, dividend.source_identity,
            self.discount_curve.day_count, risk_free_rate, dividend_yield, time, identity,
        )
