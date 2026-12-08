"""Immutable inflation curves, historical CPI and explicit swap market roles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import inflation_index, month_start
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _currency, _date, _positive, _text
from ingot.market.native_inputs import DatedCurve


@dataclass(frozen=True, slots=True)
class InflationSeasonality:
    """Twelve positive monthly multiplicative CPI factors, in time order."""

    base_date: date
    factors: tuple[float, ...]

    def __post_init__(self):
        _date(self.base_date, "seasonality base date")
        if self.base_date != month_start(self.base_date):
            raise ValueError("seasonality base date must be a month start")
        factors = tuple(self.factors)
        if len(factors) != 12:
            raise ValueError("monthly seasonality requires twelve factors")
        for value in factors:
            _positive(value, "seasonality factor")
        object.__setattr__(self, "factors", tuple(float(v) for v in factors))

    def to_quantlib(self):
        return ql.MultiplicativePriceSeasonality(
            ql.Date.from_date(self.base_date), ql.Monthly, self.factors)


@dataclass(frozen=True, slots=True)
class InflationCurve:
    """Detached unseasonalised zero/YoY rate nodes, on monthly observation dates.

    Curve rates are annualised decimals. The base month is explicit and not
    inferred from the most recent historical CPI. History consists exclusively
    of raw CPI levels (not YoY rates); the QL YoY wrapper handles historical ratios.
    """

    curve_id: str
    index_name: str
    currency: str
    asof: date
    kind: str
    base_date: date
    observation_lag: str
    day_count: str
    knots: tuple[tuple[date, float], ...]
    history: tuple[tuple[date, float], ...]
    seasonality: InflationSeasonality | None
    extrapolate: bool
    provenance: str

    def __post_init__(self):
        for field in ("curve_id", "index_name", "provenance"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        currency = _currency(self.currency, "inflation curve currency")
        object.__setattr__(self, "currency", currency)
        if inflation_index(self.index_name).currency().code() != currency:
            raise ValueError("named inflation index currency differs from curve currency")
        _date(self.asof, "inflation asof")
        _date(self.base_date, "inflation base date")
        if self.kind not in {"ZC", "YY"}:
            raise ValueError("inflation curve kind must be ZC or YY")
        lag = ql.Period(self.observation_lag)
        if lag.units() not in {ql.Months, ql.Years} or lag.length() <= 0:
            raise ValueError("monthly inflation requires positive month/year observation lag")
        if self.base_date != (ql.Date.from_date(self.asof) - lag).to_date().replace(day=1):
            raise ValueError("inflation base month must equal asof minus configured curve lag")
        day_counter(self.day_count)
        knots = tuple(self.knots)
        if (len(knots) < 2 or knots[0][0] != self.base_date
                or any(type(d) is not date or d != month_start(d)
                       or isinstance(v, bool) or not isfinite(v) or v <= -1
                       for d, v in knots)
                or any(right[0] <= left[0] for left, right in zip(knots, knots[1:]))):
            raise ValueError("inflation knots must be ordered monthly rates above -100%, starting at base")
        history = tuple(self.history)
        if (not history or any(type(d) is not date or d != month_start(d) or d > self.asof
                               or isinstance(v, bool) or not isfinite(v) or v <= 0 for d, v in history)
                or any(right[0] <= left[0] for left, right in zip(history, history[1:]))
                or self.base_date not in dict(history)):
            raise ValueError("historical CPI needs unique dated monthly levels and explicit base-month fixing")
        if self.seasonality is not None and not isinstance(self.seasonality, InflationSeasonality):
            raise TypeError("typed inflation seasonality required")
        if type(self.extrapolate) is not bool:
            raise ValueError("inflation extrapolate must be boolean")
        object.__setattr__(self, "knots", tuple((d, float(v)) for d, v in knots))
        object.__setattr__(self, "history", tuple((d, float(v)) for d, v in history))

    @property
    def source_identity(self) -> str:
        return sha256(repr(self).encode()).hexdigest()

    @property
    def base_cpi(self) -> float:
        return dict(self.history)[self.base_date]

    def to_quantlib(self, *, include_seasonality: bool = True):
        dates = [ql.Date.from_date(d) for d, _ in self.knots]
        rates = [v for _, v in self.knots]
        constructor = ql.ZeroInflationCurve if self.kind == "ZC" else ql.YoYInflationCurve
        seasonality = self.seasonality.to_quantlib() if self.seasonality and include_seasonality else None
        curve = constructor(ql.Date.from_date(self.asof), dates, rates, ql.Monthly,
                            day_counter(self.day_count), seasonality)
        if self.extrapolate:
            curve.enableExtrapolation()
        return curve


@dataclass(frozen=True, slots=True)
class InflationSwapMarket:
    """A same-currency swap's explicit discount, IBOR projection and inflation roles."""

    configuration_id: str
    discount_curve: DatedCurve
    projection_curve: DatedCurve
    projection_index: str
    inflation_curve: InflationCurve
    nominal_fixings: Mapping[tuple[str, date], float]
    provenance: str
    use_at_par_coupons_curves: bool = True
    use_at_par_coupons_trades: bool = True

    def __post_init__(self):
        for field in ("configuration_id", "projection_index", "provenance"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        if not isinstance(self.inflation_curve, InflationCurve):
            raise TypeError("typed inflation curve required")
        index = resolve_index(self.projection_index)
        if index.overnight or index.currency != self.currency:
            raise ValueError("inflation swap requires a same-currency term IBOR index")
        for curve in (self.discount_curve, self.projection_curve):
            if (not isinstance(curve, DatedCurve) or curve.currency != self.currency
                    or curve.knots[0][0] != self.asof):
                raise ValueError("inflation swap nominal curves must match currency and asof")
        if any(type(v) is not bool for v in (self.use_at_par_coupons_curves, self.use_at_par_coupons_trades)):
            raise ValueError("coupon policies must be booleans")
        history = {}
        for (name, day), value in self.nominal_fixings.items():
            if (name != self.projection_index or type(day) is not date or day > self.asof
                    or isinstance(value, bool) or not isfinite(value)):
                raise ValueError("nominal history must match the selected index, date and finite fixing")
            history[name, day] = float(value)
        object.__setattr__(self, "nominal_fixings", MappingProxyType(history))

    @property
    def asof(self):
        return self.inflation_curve.asof

    @property
    def currency(self):
        return self.inflation_curve.currency
