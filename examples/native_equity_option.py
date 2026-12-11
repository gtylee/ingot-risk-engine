"""Price an equity option using explicit, synthetic native market inputs."""
from datetime import date

from ingot.domain.equity_option import EquityOptionContract
from ingot.market.equity_option import (
    EquityBlackVolatilityPoint, EquityOptionMarket, EquitySpotQuote,
)
from ingot.market.native_inputs import DatedCurve
from ingot.products.equity_option import price_equity_option


def main():
    asof = date(2025, 1, 2)
    expiry = date(2026, 1, 2)
    equity = "ExampleEquity"
    currency = "GBP"
    contract = EquityOptionContract(
        trade_id="option-1", counterparty="counterparty-1", netting_set="netting-1", underlying_id=equity,
        currency=currency, expiry=expiry, option_type="Call", strike=100.0, quantity=250.0)
    market = EquityOptionMarket(
        configuration_id="sample",
        spot=EquitySpotQuote(quote_id="equity-spot", underlying_id=equity, currency=currency, asof=asof,
            value=104.0),
        discount_curve=DatedCurve(curve_id="payment-discount", currency=currency,
            knots=((asof, 1.0), (expiry, 0.95))),
        dividend_curve=DatedCurve(curve_id="equity-dividends", currency=currency,
            knots=((asof, 1.0), (expiry, 0.98))),
        volatility=EquityBlackVolatilityPoint(quote_id="equity-black-vol", underlying_id=equity,
            currency=currency, asof=asof,
            expiry=expiry, strike=contract.strike, volatility=0.20,
            day_count="ACT/365F"),
        provenance="explicit synthetic sample market",
    )
    result = price_equity_option(contract=contract, market=market)
    print(f"Equity spot: {market.spot.value:.2f} {currency}")
    print(f"Payment discount: {result.market.discount_factor:.6f}")
    print(f"Dividend discount: {result.market.dividend_discount_factor:.6f}")
    print(f"Equity forward: {result.market.forward:.6f} {currency}")
    print(f"Black volatility: {market.volatility.volatility:.2%}")
    print(f"Long value per unit: {result.unit_price:.6f} {currency}")
    print(f"Signed position NPV: {result.npv:,.2f} {currency}")
    print(f"Market identity: {result.market.source_identity}")


if __name__ == "__main__":
    main()
