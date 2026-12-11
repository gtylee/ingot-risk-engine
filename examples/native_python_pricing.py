"""Value a pay-fixed USD swap before its first fixing, without XML.

The two dated curves are synthetic discount factors, not live quotes.
The discount curve values cashflows and the projection curve forecasts
the floating coupons; positive NPV is value to the fixed-rate payer.
"""
from datetime import date

from ingot import (
    AnalyticsRequest, DatedCurve, MarketConfiguration, MarketInputs, Portfolio,
    Swap, SwapLeg, ValuationContext, ValuationSettings, run,
)


asof = date(2025, 1, 2)
start = date(2025, 4, 2)
end = date(2026, 4, 2)
horizon = date(2028, 1, 2)

trade = Swap(
    trade_id="sample-swap",
    counterparty="counterparty",
    netting_set="netting-set",
    legs=(
        SwapLeg(
            payer=True, currency="USD", notional=1_000_000, leg_type="fixed",
            start=start, end=end, tenor="1Y", calendar="US",
            convention="ModifiedFollowing", term_convention="ModifiedFollowing",
            day_count="30/360", fixed_rate=0.03,
        ),
        SwapLeg(
            payer=False, currency="USD", notional=1_000_000, leg_type="float",
            start=start, end=end, tenor="3M", calendar="US",
            convention="ModifiedFollowing", term_convention="ModifiedFollowing",
            day_count="ACT/360", index="USD-LIBOR-3M",
        ),
    ),
)

market = MarketInputs(
    asof=asof,
    curves=(
        DatedCurve(
            curve_id="usd-discount", currency="USD",
            knots=((asof, 1.0), (horizon, 0.91)), extrapolate=True,
        ),
        DatedCurve(
            curve_id="usd-libor-projection", currency="USD",
            knots=((asof, 1.0), (horizon, 0.89)), extrapolate=True,
        ),
    ),
    fixings={},
    provenance="sample market nodes supplied by caller",
)

request = AnalyticsRequest(
    context=ValuationContext(asof=asof, base_currency="USD"),
    portfolio=Portfolio(trades=(trade,)),
    market=market,
    market_configuration=MarketConfiguration(
        configuration_id="sample-pricing-market",
        discount_curves={"USD": "usd-discount"},
        projection_curves={"USD-LIBOR-3M": "usd-libor-projection"},
    ),
    settings=ValuationSettings(use_at_par_coupons_trades=True),
)

result = run(request=request)
valuation = result.pricing.trades[0]
print(f"{valuation.trade_id}: {valuation.currency} {valuation.npv:,.2f}")
print(f"Priced {len(result.pricing.cashflows)} contractual cashflows")
