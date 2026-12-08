"""Price a mixed GBP swap, cash bond and European equity option portfolio.

The example shares one bootstrapped discount curve across products. All
quotes are synthetic, and only deterministic price analytics are requested.
"""
from datetime import date

from ingot import (
    AnalyticsRequest, BondContract, DatedCurve, DepositQuote,
    EquityBlackVolatilityPoint, EquityOptionContract, EquitySpotQuote,
    MarketConfiguration, MarketInputs, NativeCurveRecipe,
    NativeEquityMarketSelection, NativeProductMarketInputs, Portfolio,
    Swap, SwapLeg, ValuationContext, run,
)
from ingot.cashflows.schedules import ScheduleTerms


def build_request():
    asof, start, end = date(2024, 2, 29), date(2024, 4, 2), date(2026, 4, 2)
    ccy, index = "GBP", "GBP-LIBOR-3M"
    discount = NativeCurveRecipe("discount", ccy, tuple(
        DepositQuote(tenor, rate, tenor, 0, "UK", "MF", False, "ACT/365F")
        for tenor, rate in (("3M", .03), ("1Y", .032), ("3Y", .036), ("5Y", .04))),
        day_count="ACT/360")
    projection = DatedCurve("projection", ccy, ((asof, 1.0), (date(2028, 6, 1), .83)))
    dividend = DatedCurve("dividend", ccy, ((asof, 1.0), (date(2028, 6, 1), .91)))
    market = MarketInputs(asof, (discount, projection, dividend), {}, "synthetic mixed GBP market")
    config = MarketConfiguration("native-mixed", {ccy: "discount"}, {index: "projection"})

    swap = Swap("swap", "counterparty", "netting", (
        SwapLeg(True, ccy, 1e6, "fixed", start, end, "1Y", "UK", "MF", "MF",
                "ACT/365F", fixed_rate=.04),
        SwapLeg(False, ccy, 1e6, "float", start, end, "3M", "UK", "MF", "MF",
                "ACT/365F", index=index, fixing_days_explicit=False),
    ))
    coupon = ScheduleTerms(
        start=start, end=end, tenor="6M", calendar="UK", convention="MF",
        term_convention="MF", rule="Forward", end_of_month=False,
        payment_lag=0, payment_calendar="UK", payment_convention="MF",
        coupon_day_count="ACT/365F", notional=100_000, payer=False, fixed_rate=.04)
    bond = BondContract(
        "bond", "sample-bond", ccy, start, end, 2, "UK", 100_000, 1.0,
        reference_curve_id="discount", coupon_terms=coupon)

    expiry = date(2025, 4, 2)
    option = EquityOptionContract(
        "call", "counterparty", "netting", "SAMPLE", ccy, expiry, "Call", 100., 1000.)
    equity_data = NativeEquityMarketSelection(
        "native-equity", EquitySpotQuote("spot", "SAMPLE", ccy, asof, 105.),
        (EquityBlackVolatilityPoint("vol", "SAMPLE", ccy, asof, expiry, 100., .25, "ACT/ACT"),),
        "discount", "dividend", "synthetic spot and selected Black vol")
    return AnalyticsRequest(
        ValuationContext(asof, ccy), Portfolio((swap, bond, option)), market, config,
        product_market=NativeProductMarketInputs(equities=(equity_data,)))


def main():
    result = run(build_request())
    for valuation in result.pricing.trades:
        print(f"{valuation.product_type:12} {valuation.trade_id:8} {valuation.currency} {valuation.npv:,.2f}")
    print(f"Total GBP NPV: {sum(result.pricing.npvs.values()):,.2f}")
    bond = result.pricing.bonds[0]
    print(f"Bond clean/dirty quotation: {bond.clean_price_per100:.4f}/{bond.dirty_price_per100:.4f}")
    option = result.pricing.equity_options[0]
    print(f"Equity option unit price: {option.unit_price:.4f}")


if __name__ == "__main__":
    main()
