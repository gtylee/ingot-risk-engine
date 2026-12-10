"""Market-curve FX marks on the original configured LGM scenario grid."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Callable

import numpy as np
import QuantLib as ql

from ingot.domain import FXForward
from ingot.products.fx_option import FxOptionContract
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket


def price_lgm_fx_forward(trade: FXForward, settlement: date,
                         market: LgmScenarioMarket) -> np.ndarray:
    """Raw measure-currency marks of the two deliverable currency cashflows."""
    dates = market.paths.grid.calendar_dates
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    for row, value in iter_lgm_fx_forward_marks(trade, settlement, market, dates):
        result[row] = value
    return result


def iter_lgm_fx_forward_marks(trade, settlement, market, dates):
    """Shared deliverable-leg selection and mark arithmetic, including AAD."""
    if settlement < trade.maturity:
        raise ValueError("resolved FX settlement precedes the contractual date")
    for row, today in enumerate(dates):
        if today >= settlement:
            break
        yield row, (
            market.cashflow_mark(trade.bought_currency, trade.bought_amount, today, settlement)
            - market.cashflow_mark(trade.sold_currency, trade.sold_amount, today, settlement))


def price_lgm_fx_option(contract: FxOptionContract, market: LgmScenarioMarket,
                        stddev: Callable[[date, date, float], float]) -> np.ndarray:
    """European analytic-market repricing using the configured volatility decay.

    This is the source BSM market engine on moved rates and spot, not an
    analytic cross-asset LGM option value. Only future, cash-settled expiry
    marks are represented; a paid cashflow ledger is intentionally separate.
    """
    contract.require_cash_at_expiry()
    dates = market.paths.grid.calendar_dates
    if contract.expiry > dates[0] and contract.expiry not in dates:
        raise ValueError("FX option expiry must be an exact scenario-grid date")
    if (contract.premium_amount and contract.premium_pay_date is not None
            and contract.premium_pay_date > dates[0]
            and contract.premium_pay_date not in dates):
        raise ValueError("FX option premium payment must be an exact scenario-grid date")
    result = np.zeros((len(dates), len(market.paths.path_ids)))
    bought, sold = contract.bought_currency, contract.sold_currency
    for row, today in enumerate(dates):
        if today < contract.expiry:
            forward = market.fx_forward(bought, sold, today, contract.expiry)
            discount = market.conditional_bond(sold, today, contract.expiry)
            conversion = (1.0 if sold == market.measure_currency
                          else market.fx_spot(sold, market.measure_currency, today))
            vol_std = float(stddev(today, contract.expiry, contract.strike))
            if not isfinite(vol_std) or vol_std < 0:
                raise ValueError("FX option standard deviation must be finite and nonnegative")
            kind = ql.Option.Call if contract.option_type == "Call" else ql.Option.Put
            option = np.fromiter((ql.blackFormula(kind, contract.strike, f, vol_std)
                                  for f in forward), float, count=len(forward))
            result[row] += contract.position * contract.bought_amount * discount * option * conversion
        if (contract.premium_amount and contract.premium_currency is not None
                and contract.premium_pay_date is not None
                and today < contract.premium_pay_date):
            result[row] += market.cashflow_mark(
                contract.premium_currency,
                -contract.position * contract.premium_amount,
                today, contract.premium_pay_date,
            )
    return result
