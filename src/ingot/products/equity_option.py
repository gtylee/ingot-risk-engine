"""European equity option valuation on explicit selected market data."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import QuantLib as ql

from ingot.domain.equity_option import EquityOptionContract
from ingot.market.equity_option import EquityOptionMarket, ResolvedEquityOptionMarket


@dataclass(frozen=True, slots=True)
class EquityOptionPrice:
    """Unit long-option value and signed currency NPV, with market lineage."""

    trade_id: str
    currency: str
    unit_price: float
    quantity: float
    position: int
    npv: float
    market: ResolvedEquityOptionMarket


def price_equity_option(
    contract: EquityOptionContract, market: EquityOptionMarket,
) -> EquityOptionPrice:
    """Value a future, cash-settled European option in its own currency.

    This uses QuantLib's unshifted Black formula, as for INGOT's FX option
    kernels, with the selected equity forward, discount and volatility time.
    No QuantLib evaluation-date, fixing history or mutable curve handle is
    changed. The caller owns any premium, settlement or FX conversions.
    """
    if not isinstance(contract, EquityOptionContract):
        raise TypeError("typed equity option contract is required")
    if not isinstance(market, EquityOptionMarket):
        raise TypeError("typed equity option market is required")
    resolved = market.resolve(
        underlying_id=contract.underlying_id, currency=contract.currency,
        expiry=contract.expiry, strike=contract.strike)
    kind = ql.Option.Call if contract.option_type == "Call" else ql.Option.Put
    unit_price = float(ql.blackFormula(
        kind, contract.strike, resolved.forward, resolved.stddev, resolved.discount_factor))
    if not isfinite(unit_price) or unit_price < 0:
        raise ValueError("equity option unit price must be nonnegative and finite")
    unit_price = 0.0 if unit_price == 0 else unit_price
    npv = contract.position * contract.quantity * unit_price
    if not isfinite(npv):
        raise ValueError("equity option NPV must remain finite")
    return EquityOptionPrice(
        contract.trade_id, contract.currency, unit_price,
        contract.quantity, contract.position, npv, resolved)
