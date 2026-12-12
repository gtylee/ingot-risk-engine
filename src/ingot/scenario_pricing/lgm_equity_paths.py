"""Raw European equity marks on a source-bound rates/FX/equity scenario grid.

Equity prices use the moved market engine (cash-and-carry and Black), not
an analytic option formula under the joint LGM measure. That measure
determines how the caller generated the bound equity spot paths; a trade
does not receive an extra quanto adjustment. This module owns no XML,
term-structure mechanics, simulation or numeraire deflation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import sqrt
from typing import Callable

import numpy as np

from ingot.domain.equity_forward import EquityForwardContract
from ingot.domain.equity_option import EquityOptionContract
from ingot.domain.validation import _currency, _date, _finite, _positive, _text
from ingot.exposure.array_storage import Float64Array
from ingot.numerical.backend import NumericalBackend
from ingot.products.black_option import black_graph_value
from .lgm_market import LgmScenarioMarket


PathDiscount = Callable[[date, date], float | np.ndarray]


@dataclass(frozen=True, slots=True, kw_only=True)
class EquityLgmPathMarket:
    """One aligned spot matrix and two independently selected moving curve roles.

    Forecast and payment discount callbacks each receive (valuation, payment).
    The source adapter supplies the matching curve roles and the static dividend
    discount ratio. All inputs describe one local-currency equity on the
    market's exact ordered date/path axes. Volatility is bounded to a flat,
    Actual/365 Fixed forward-variance surface; no stochastic dividend or vol.
    """

    market: LgmScenarioMarket = field(repr=False)
    underlying_id: str
    currency: str
    equity_spot: Float64Array | np.ndarray = field(repr=False)
    forecast_discount: PathDiscount = field(repr=False)
    dividend_discount: Callable[[date, date], float] = field(repr=False)
    payment_discount: PathDiscount = field(repr=False)
    volatility: float

    def __post_init__(self) -> None:
        if not isinstance(self.market, LgmScenarioMarket):
            raise TypeError("equity marks require the bound LGM scenario market")
        code = _currency(self.currency, "equity path currency")
        if code not in self.market.spec.currencies:
            raise ValueError("equity currency is not on the common LGM market")
        name = _text(self.underlying_id, "equity path underlying")
        for callback in (self.forecast_discount, self.dividend_discount, self.payment_discount):
            if not callable(callback):
                raise TypeError("equity scenario market requires explicit curve-role discount callbacks")
        _finite(self.volatility, "equity path volatility")
        if self.volatility < 0.0:
            raise ValueError("flat equity path volatility cannot be negative")
        shape = (len(self.market.paths.grid.calendar_dates), len(self.market.paths.path_ids))
        spots = Float64Array.from_values(self.equity_spot, shape, name="equity spot paths")
        if np.any(spots.array <= 0.0) or not np.all(spots.row(0) == spots.row(0)[0]):
            raise ValueError("equity path spots must be positive with a common initial spot")
        object.__setattr__(self, "currency", code)
        object.__setattr__(self, "underlying_id", name)
        object.__setattr__(self, "equity_spot", spots)
        object.__setattr__(self, "volatility", float(self.volatility))


@dataclass(frozen=True, slots=True, kw_only=True)
class EquityLgmPremium:
    """An explicit positive, local-currency premium paid by the long side."""

    currency: str
    pay_date: date
    amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "currency", _currency(self.currency, "equity premium currency"))
        _date(self.pay_date, "equity premium payment date")
        _positive(self.amount, "equity premium amount")
        object.__setattr__(self, "amount", float(self.amount))


def _curve_discount(value, spot: np.ndarray, role: str, *, scalar_only: bool = False):
    if np.ma.isMaskedArray(value) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"equity {role} discount cannot be masked or boolean")
    discount = np.asarray(value)
    if (discount.dtype.kind not in "fiu"
            or (discount.ndim != 0 and (scalar_only or discount.shape != spot.shape))
            or not np.isfinite(discount).all() or np.any(discount <= 0.0)):
        raise ValueError(f"equity {role} requires positive finite discounts on the exact path axis")
    return np.asarray(discount, dtype=np.float64)


def _forward_value(spot, forecast_discount, dividend_discount, payment_discount):
    forecast = _curve_discount(forecast_discount, spot, "forecast")
    dividend = _curve_discount(dividend_discount, spot, "static dividend", scalar_only=True)
    payment = _curve_discount(payment_discount, spot, "payment")
    return spot * dividend / forecast, payment


def _local_forward_pv(trade, spot, forecast_discount, dividend_discount, payment_discount):
    forward, payment = _forward_value(spot, forecast_discount, dividend_discount, payment_discount)
    return (trade.position * trade.quantity) * (forward - trade.strike) * payment


def _local_option_pv(trade, spot, forecast_discount, dividend_discount, payment_discount, stddev):
    forward, payment = _forward_value(spot, forecast_discount, dividend_discount, payment_discount)
    call = trade.option_type == "Call"
    if stddev == 0.0:
        unit = np.maximum(forward - trade.strike if call else trade.strike - forward, 0.0)
    else:
        ops = NumericalBackend.numpy()
        unit = black_graph_value(forward, ops.array(trade.strike), ops.array(stddev), call, ops=ops)
    return (trade.position * trade.quantity) * unit * payment


def _require_market(trade, binding):
    if not isinstance(binding, EquityLgmPathMarket):
        raise TypeError("typed equity scenario market binding required")
    if (trade.underlying_id, trade.currency) != (binding.underlying_id, binding.currency):
        raise ValueError("equity trade underlying/currency differs from its scenario binding")
    return binding.market.paths.grid.calendar_dates


def price_lgm_equity_forward(trade: EquityForwardContract, binding: EquityLgmPathMarket) -> np.ndarray:
    """Price signed cash settlement in raw reporting currency; ex-payment at maturity."""
    if not isinstance(trade, EquityForwardContract):
        raise TypeError("typed equity forward contract required")
    dates = _require_market(trade, binding)
    marks = np.zeros(binding.equity_spot.shape, dtype=np.float64)
    for row, today in enumerate(dates):
        if today >= trade.maturity:
            break
        local = _local_forward_pv(
            trade, binding.equity_spot.row(row), binding.forecast_discount(today, trade.maturity),
            binding.dividend_discount(today, trade.maturity), binding.payment_discount(today, trade.maturity))
        marks[row] = binding.market.local_to_reporting(trade.currency, local, today)
    marks.setflags(write=False)
    return marks


def price_lgm_equity_option(trade: EquityOptionContract, binding: EquityLgmPathMarket, *,
                           premium: EquityLgmPremium | None = None) -> np.ndarray:
    """Price the cash European option and any unpaid premium, with one reporting FX."""
    if not isinstance(trade, EquityOptionContract):
        raise TypeError("typed cash European equity option contract required")
    dates = _require_market(trade, binding)
    if premium is not None and (not isinstance(premium, EquityLgmPremium)
            or premium.currency != trade.currency or premium.pay_date not in dates
            or not dates[0] < premium.pay_date <= trade.expiry):
        raise ValueError("equity premium must be a future exact-grid payment in the option currency")
    marks = np.zeros(binding.equity_spot.shape, dtype=np.float64)
    for row, today in enumerate(dates):
        if today >= trade.expiry:
            break
        spot = binding.equity_spot.row(row)
        local = _local_option_pv(
            trade, spot, binding.forecast_discount(today, trade.expiry),
            binding.dividend_discount(today, trade.expiry), binding.payment_discount(today, trade.expiry),
            binding.volatility * sqrt((trade.expiry - today).days / 365.0))
        if premium is not None and today < premium.pay_date:
            discount = _curve_discount(
                binding.payment_discount(today, premium.pay_date), spot, "premium payment")
            local = local - trade.position * premium.amount * discount
        marks[row] = binding.market.local_to_reporting(trade.currency, local, today)
    marks.setflags(write=False)
    return marks


__all__ = ["EquityLgmPathMarket", "EquityLgmPremium", "price_lgm_equity_forward", "price_lgm_equity_option"]
