"""Dated equity Black adapter and European option operation handlers."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import erf, isfinite, log, sqrt

import numpy as np
import QuantLib as ql

from ingot.domain.equity_option import EquityOptionContract
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.equity_option import EquityOptionMarket
from ingot.products.capabilities import ProductCapability
from ingot.products.equity_option import EquityOptionPrice, price_equity_option


@dataclass(frozen=True, slots=True)
class DatedEquityBlackOption:
    """Contract/market pair with an explicit valuation date and lifecycle check."""
    contract: EquityOptionContract
    market: EquityOptionMarket

    def __post_init__(self):
        if not isinstance(self.contract, EquityOptionContract) or not isinstance(self.market, EquityOptionMarket):
            raise TypeError("dated equity option requires typed contract and market")
        if self.contract.expiry <= self.market.asof:
            raise UnsupportedAnalyticsError(
                "expired or expiry-day option requires an explicit lifecycle/settlement event")


def price_dated_equity_black(option: DatedEquityBlackOption) -> EquityOptionPrice:
    if not isinstance(option, DatedEquityBlackOption):
        raise TypeError("dated equity Black adapter input is required")
    return price_equity_option(option.contract, option.market)


def value_equity_option_on_states(option: DatedEquityBlackOption, log_spots) -> np.ndarray:
    """Conditional Black values at the selected date for states in log-spot coordinates."""
    resolved = option.market.resolve(
        underlying_id=option.contract.underlying_id, currency=option.contract.currency,
        expiry=option.contract.expiry, strike=option.contract.strike)
    logs = np.asarray(log_spots, dtype=np.float64)
    if logs.ndim != 1 or not np.isfinite(logs).all():
        raise ValueError("equity states must be a finite one-dimensional log-spot vector")
    # Preserve the selected carry and discount roles while replacing only spot.
    carry = resolved.forward / option.market.spot.value
    forwards = np.exp(logs) * carry
    if not np.isfinite(forwards).all() or np.any(forwards <= 0):
        raise ValueError("equity state forwards must remain positive and finite")
    kind = ql.Option.Call if option.contract.option_type == "Call" else ql.Option.Put
    signed = option.contract.position * option.contract.quantity
    values = np.fromiter((signed * float(ql.blackFormula(
        kind, option.contract.strike, float(fwd), resolved.stddev,
        resolved.discount_factor)) for fwd in forwards), dtype=np.float64, count=len(forwards))
    if not np.isfinite(values).all():
        raise ValueError("equity option state values must remain finite")
    return values


def paid_equity_option_cashflow(option: DatedEquityBlackOption, *, event_date: date,
                                spot_at_expiry: float) -> tuple[tuple[date, str, float], ...]:
    if event_date != option.contract.expiry:
        raise UnsupportedAnalyticsError("equity option cashflow requires its dated expiry event")
    if not isfinite(spot_at_expiry) or spot_at_expiry <= 0:
        raise ValueError("expiry spot must be positive and finite")
    intrinsic = (max(spot_at_expiry - option.contract.strike, 0.0)
                 if option.contract.option_type == "Call"
                 else max(option.contract.strike - spot_at_expiry, 0.0))
    amount = option.contract.position * option.contract.quantity * intrinsic
    return ((event_date, option.contract.currency, amount),)


def equity_option_log_spot_delta(option: DatedEquityBlackOption) -> float:
    resolved = option.market.resolve(
        underlying_id=option.contract.underlying_id, currency=option.contract.currency,
        expiry=option.contract.expiry, strike=option.contract.strike)
    kind = ql.Option.Call if option.contract.option_type == "Call" else ql.Option.Put
    if resolved.stddev == 0.0:
        if resolved.forward == option.contract.strike:
            raise UnsupportedAnalyticsError("log-spot delta is undefined at zero-volatility ATM")
        probability = (1.0 if resolved.forward > option.contract.strike else 0.0)
        if option.contract.option_type == "Put":
            probability -= 1.0
    else:
        d1 = (log(resolved.forward / option.contract.strike)
              + 0.5 * resolved.stddev * resolved.stddev) / resolved.stddev
        signed_d1 = d1 if option.contract.option_type == "Call" else -d1
        probability = 0.5 * (1.0 + erf(signed_d1 / sqrt(2.0)))
        if option.contract.option_type == "Put":
            probability = -probability
    d_forward = resolved.discount_factor * probability
    return option.contract.position * option.contract.quantity * d_forward * resolved.forward


EQUITY_EUROPEAN_OPTION = ProductCapability(
    product="EuropeanEquityOption",
    handlers={"price": price_dated_equity_black,
              "value_on_states": value_equity_option_on_states,
              "paid_cashflows": paid_equity_option_cashflow,
              "state_delta": equity_option_log_spot_delta},
    unsupported={},
    market_roles=("equity_spot", "discount_curve", "dividend_curve", "forecast_curve", "black_volatility_point"),
    lifecycle_events=("expiry", "cash_settlement_on_expiry"),
)
