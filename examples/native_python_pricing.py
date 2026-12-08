"""Price a small swap directly from Python values, without ORE input files."""
from datetime import date

from ingot import (
    AnalyticsRequest, DatedCurve, MarketConfiguration, MarketInputs, Portfolio,
    Swap, SwapLeg, ValuationContext, ValuationSettings, run,
)


asof = date(2025, 1, 2)
start = date(2025, 4, 2)
end = date(2026, 4, 2)
horizon = date(2028, 1, 2)

trade = Swap("sample-swap", "counterparty", "netting-set", (
    SwapLeg(True, "USD", 1_000_000, "fixed", start, end, "1Y", "US",
            "ModifiedFollowing", "ModifiedFollowing", "30/360", fixed_rate=0.03),
    SwapLeg(False, "USD", 1_000_000, "float", start, end, "3M", "US",
            "ModifiedFollowing", "ModifiedFollowing", "ACT/360",
            index="USD-LIBOR-3M"),
))

market = MarketInputs(
    asof=asof,
    curves=(
        DatedCurve("usd-discount", "USD",
                   ((asof, 1.0), (horizon, 0.91)), extrapolate=True),
        DatedCurve("usd-libor-projection", "USD",
                   ((asof, 1.0), (horizon, 0.89)), extrapolate=True),
    ),
    fixings={},
    provenance="sample market nodes supplied by caller",
)

request = AnalyticsRequest(
    context=ValuationContext(asof, "USD"),
    portfolio=Portfolio((trade,)),
    market=market,
    market_configuration=MarketConfiguration(
        "sample-pricing-market",
        discount_curves={"USD": "usd-discount"},
        projection_curves={"USD-LIBOR-3M": "usd-libor-projection"},
    ),
    settings=ValuationSettings(use_at_par_coupons_trades=True),
)

result = run(request)
valuation = result.pricing.trades[0]
print(f"{valuation.trade_id}: {valuation.currency} {valuation.npv:,.2f}")
print(f"Priced {len(result.pricing.cashflows)} contractual cashflows")
