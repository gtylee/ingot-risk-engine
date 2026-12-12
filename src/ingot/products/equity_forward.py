"""Linear equity forward valuation on separate carry and payment curves."""
from __future__ import annotations

from math import isfinite

from ingot.domain.equity_forward import EquityForwardContract
from ingot.errors import UnsupportedInputError
from ingot.market.equity_option import EquitySpotQuote, equity_discount_factor, equity_forward_level
from ingot.market.native_inputs import DatedCurve


def price_equity_forward(
    contract: EquityForwardContract,
    *,
    spot: EquitySpotQuote,
    forecast_curve: DatedCurve,
    dividend_curve: DatedCurve,
    payment_curve: DatedCurve,
) -> float:
    """Calculate the signed local NPV; no FX conversion, option or vol input."""
    if not isinstance(contract, EquityForwardContract) or not isinstance(spot, EquitySpotQuote):
        raise TypeError("typed equity forward and spot quote are required")
    if ((contract.underlying_id, contract.currency) != (spot.underlying_id, spot.currency)
            or contract.maturity <= spot.asof):
        raise UnsupportedInputError("equity forward requires matching market and future maturity")
    for curve in (forecast_curve, dividend_curve, payment_curve):
        if not isinstance(curve, DatedCurve) or curve.currency != contract.currency:
            raise ValueError("forward curve currency must match the contract")
        curve.resolve(spot.asof)
    forward = equity_forward_level(
        spot.value,
        equity_discount_factor(dividend_curve, contract.maturity),
        equity_discount_factor(forecast_curve, contract.maturity),
    )
    payment_df = equity_discount_factor(payment_curve, contract.maturity)
    npv = contract.position * contract.quantity * (forward - contract.strike) * payment_df
    if not isfinite(npv):
        raise ValueError("equity forward NPV must remain finite")
    return npv
