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
        "option-1", "counterparty-1", "netting-1", equity,
        currency, expiry, "Call", 100.0, 250.0)
    market = EquityOptionMarket(
        "sample", EquitySpotQuote("equity-spot", equity, currency, asof, 104.0),
        DatedCurve("payment-discount", currency, ((asof, 1.0), (expiry, 0.95))),
        DatedCurve("equity-dividends", currency, ((asof, 1.0), (expiry, 0.98))),
        EquityBlackVolatilityPoint("equity-black-vol", equity, currency, asof,
                                   expiry, contract.strike, 0.20, "ACT/365F"),
        "explicit synthetic sample market",
    )
    result = price_equity_option(contract, market)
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
