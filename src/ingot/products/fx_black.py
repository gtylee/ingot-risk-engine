"""Generic dated Garman-Kohlhagen Black volatility targets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import erf, exp, isfinite, log, sqrt

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class FxBlackExpiry:
    label: str
    date: date

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("FX option expiry label is required")
        if isinstance(self.date, datetime) or not isinstance(self.date, date):
            raise ValueError("FX option expiry must be a calendar date")


@dataclass(frozen=True, slots=True)
class FxBlackTarget:
    expiry_label: str
    expiry: date
    spot_domestic_per_foreign: float
    date_forward: float
    helper_forward: float
    strike: float
    volatility: float
    domestic_time: float
    target_price: float
    independent_price: float
    price_residual: float
    option_type: str


@dataclass(frozen=True, slots=True)
class FxBlackTargetSet:
    asof: date
    foreign_currency: str
    domestic_currency: str
    spot_domestic_per_foreign: float
    quote_volatility: float
    quote_expiry: date
    quote_residual: float
    targets: tuple[FxBlackTarget, ...]
    volatility_curve: ql.BlackConstantVol


@dataclass(frozen=True, slots=True)
class FxBlackTargetSpec:
    asof: date
    foreign_currency: str
    domestic_currency: str
    spot_domestic_per_foreign: float
    quote_volatility: float
    quote_expiry: date
    volatility_calendar: ql.Calendar
    volatility_day_counter: ql.DayCounter
    expiries: tuple[FxBlackExpiry, ...]
    domestic_curve: ql.YieldTermStructure
    foreign_curve: ql.YieldTermStructure
    use_domestic_time_for_foreign_curve: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.asof, datetime) or not isinstance(self.asof, date):
            raise ValueError("FX Black asof must be a calendar date")
        for name in ("foreign_currency", "domestic_currency"):
            value = getattr(self, name)
            if (not isinstance(value, str) or len(value.strip()) != 3
                    or not value.strip().isalpha()):
                raise ValueError(f"{name} must be an explicit three-letter code")
        if self.foreign_currency.upper() == self.domestic_currency.upper():
            raise ValueError("FX Black currencies must differ")
        if (not isfinite(float(self.spot_domestic_per_foreign))
                or self.spot_domestic_per_foreign <= 0
                or not isfinite(float(self.quote_volatility))
                or self.quote_volatility < 0):
            raise ValueError("FX spot must be positive and volatility nonnegative")
        if isinstance(self.quote_expiry, datetime) or not isinstance(self.quote_expiry, date):
            raise ValueError("FX volatility quote expiry must be a calendar date")
        if self.quote_expiry <= self.asof:
            raise ValueError("FX volatility quote expiry must follow asof")
        if not isinstance(self.volatility_calendar, ql.Calendar) or self.volatility_day_counter is None:
            raise ValueError("FX volatility calendar and day counter must be explicit")
        if not self.expiries or any(not isinstance(item, FxBlackExpiry) for item in self.expiries):
            raise ValueError("FX Black target expiries are required")
        if (not isinstance(self.domestic_curve, ql.YieldTermStructure)
                or not isinstance(self.foreign_curve, ql.YieldTermStructure)):
            raise ValueError("FX Black requires explicit domestic and foreign curves")
        if (not isinstance(self.use_domestic_time_for_foreign_curve, bool)
                or len({item.date for item in self.expiries}) != len(self.expiries)
                or any(item.date <= self.asof for item in self.expiries)
                or any(a.date >= b.date for a, b in zip(self.expiries, self.expiries[1:]))):
            raise ValueError("FX target expiries must be strictly increasing future dates")
        anchor = ql.Date.from_date(self.asof)
        if (self.domestic_curve.referenceDate() != anchor
                or self.foreign_curve.referenceDate() != anchor):
            raise ValueError("FX discount curves must share the explicit asof date")


def _cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _qdate(value: date) -> ql.Date:
    return ql.Date.from_date(value)


def build_fx_black_targets(spec: FxBlackTargetSpec) -> FxBlackTargetSet:
    """Create constant-vol market state and independently checked Black prices."""
    if not isinstance(spec, FxBlackTargetSpec):
        raise TypeError("typed FX Black target inputs are required")
    asof_q = _qdate(spec.asof)
    quote_expiry_q = _qdate(spec.quote_expiry)
    vol = ql.BlackConstantVol(asof_q, spec.volatility_calendar,
                              spec.quote_volatility, spec.volatility_day_counter)
    quote_residual = float(vol.blackVol(quote_expiry_q, 0.0)) - spec.quote_volatility
    if not isfinite(quote_residual) or abs(quote_residual) > 1e-15:
        raise ArithmeticError("constant FX volatility does not reproduce its quote")
    targets = []
    for expiry in spec.expiries:
        expiry_q = _qdate(expiry.date)
        domestic_time = float(spec.domestic_curve.timeFromReference(expiry_q))
        if not isfinite(domestic_time) or domestic_time <= 0:
            raise ValueError("FX domestic curve time must be positive")
        domestic_date_df = float(spec.domestic_curve.discount(expiry_q))
        foreign_date_df = float(spec.foreign_curve.discount(expiry_q))
        date_forward = (spec.spot_domestic_per_foreign
                        * foreign_date_df / domestic_date_df)
        foreign_time = (domestic_time if spec.use_domestic_time_for_foreign_curve
                        else float(spec.foreign_curve.timeFromReference(expiry_q)))
        domestic_time_df = float(spec.domestic_curve.discount(domestic_time))
        foreign_time_df = float(spec.foreign_curve.discount(foreign_time))
        helper_forward = (spec.spot_domestic_per_foreign
                          * foreign_time_df / domestic_time_df)
        strike = date_forward
        option_type = ql.Option.Call if strike >= helper_forward else ql.Option.Put
        stddev = spec.quote_volatility * sqrt(domestic_time)
        price = float(ql.blackFormula(
            option_type, strike, helper_forward, stddev, domestic_time_df))
        if stddev <= 1e-14:
            independent = domestic_time_df * max(
                helper_forward - strike if option_type == ql.Option.Call
                else strike - helper_forward, 0.0)
        else:
            signed = 1.0 if option_type == ql.Option.Call else -1.0
            d1 = (log(helper_forward / strike) + 0.5 * stddev * stddev) / stddev
            d2 = d1 - stddev
            independent = domestic_time_df * signed * (
                helper_forward * _cdf(signed * d1)
                - strike * _cdf(signed * d2))
        residual = price - independent
        if (not all(isfinite(value) for value in (
                domestic_date_df, foreign_date_df, date_forward,
                domestic_time_df, foreign_time_df, helper_forward,
                strike, price, independent, residual))
                or min(domestic_date_df, foreign_date_df, domestic_time_df,
                       foreign_time_df, date_forward, helper_forward, strike) <= 0
                or abs(residual) > 1e-12):
            raise ArithmeticError(f"FX Black target {expiry.label} failed independent repricing")
        targets.append(FxBlackTarget(
            expiry.label, expiry.date, spec.spot_domestic_per_foreign,
            date_forward, helper_forward, strike, spec.quote_volatility,
            domestic_time, price, independent, residual,
            "Call" if option_type == ql.Option.Call else "Put"))
    return FxBlackTargetSet(
        spec.asof, spec.foreign_currency.upper(), spec.domestic_currency.upper(),
        float(spec.spot_domestic_per_foreign), float(spec.quote_volatility),
        spec.quote_expiry, quote_residual, tuple(targets), vol)


__all__ = ["FxBlackExpiry", "FxBlackTarget", "FxBlackTargetSet", "FxBlackTargetSpec",
           "build_fx_black_targets"]
