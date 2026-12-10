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
    discount = NativeCurveRecipe(curve_id="discount", currency=ccy, quotes=tuple(
        DepositQuote(quote_id=tenor, rate=rate, tenor=tenor, settlement_days=0, calendar="UK",
            convention="MF", end_of_month=False, day_count="ACT/365F")
        for tenor, rate in (("3M", .03), ("1Y", .032), ("3Y", .036), ("5Y", .04))),
        day_count="ACT/360")
    projection = DatedCurve(curve_id="projection", currency=ccy, knots=((asof, 1.0), (date(2028, 6, 1), .83)))
    dividend = DatedCurve(curve_id="dividend", currency=ccy, knots=((asof, 1.0), (date(2028, 6, 1), .91)))
    market = MarketInputs(asof=asof, curves=(discount, projection, dividend), fixings={},
        provenance="synthetic mixed GBP market")
    config = MarketConfiguration(configuration_id="native-mixed", discount_curves={ccy: "discount"},
        projection_curves={index: "projection"})

    swap = Swap(trade_id="swap", counterparty="counterparty", netting_set="netting", legs=(
        SwapLeg(payer=True, currency=ccy, notional=1e6, leg_type="fixed", start=start, end=end,
            tenor="1Y", calendar="UK", convention="MF", term_convention="MF",
            day_count="ACT/365F", fixed_rate=.04),
        SwapLeg(payer=False, currency=ccy, notional=1e6, leg_type="float", start=start, end=end,
            tenor="3M", calendar="UK", convention="MF", term_convention="MF",
            day_count="ACT/365F", index=index, fixing_days_explicit=False),
    ))
    coupon = ScheduleTerms(
        start=start, end=end, tenor="6M", calendar="UK", convention="MF",
        term_convention="MF", rule="Forward", end_of_month=False,
        payment_lag=0, payment_calendar="UK", payment_convention="MF",
        coupon_day_count="ACT/365F", notional=100_000, payer=False, fixed_rate=.04)
    bond = BondContract(
        trade_id="bond", security_id="sample-bond", currency=ccy, issue_date=start, maturity_date=end,
        settlement_days=2, settlement_calendar="UK", face_amount=100_000, holdings=1.0,
        reference_curve_id="discount", coupon_terms=coupon)

    expiry = date(2025, 4, 2)
    option = EquityOptionContract(
        trade_id="call", counterparty="counterparty", netting_set="netting", underlying_id="SAMPLE",
        currency=ccy, expiry=expiry, option_type="Call", strike=100., quantity=1000.)
    equity_data = NativeEquityMarketSelection(
        configuration_id="native-equity",
        spot=EquitySpotQuote(quote_id="spot", underlying_id="SAMPLE", currency=ccy, asof=asof, value=105.),
        volatility_points=(EquityBlackVolatilityPoint(quote_id="vol", underlying_id="SAMPLE",
            currency=ccy, asof=asof, expiry=expiry, strike=100., volatility=.25, day_count="ACT/ACT"),),
        discount_curve_id="discount", dividend_curve_id="dividend",
        provenance="synthetic spot and selected Black vol")
    return AnalyticsRequest(
        context=ValuationContext(asof=asof, base_currency=ccy),
        portfolio=Portfolio(trades=(swap, bond, option)), market=market, market_configuration=config,
        product_market=NativeProductMarketInputs(equities=(equity_data,)))


def main():
    result = run(request=build_request())
    for valuation in result.pricing.trades:
        print(f"{valuation.product_type:12} {valuation.trade_id:8} {valuation.currency} {valuation.npv:,.2f}")
    print(f"Total GBP NPV: {sum(result.pricing.npvs.values()):,.2f}")
    bond = result.pricing.bonds[0]
    print(f"Bond clean/dirty quotation: {bond.clean_price_per100:.4f}/{bond.dirty_price_per100:.4f}")
    option = result.pricing.equity_options[0]
    print(f"Equity option unit price: {option.unit_price:.4f}")


if __name__ == "__main__":
    main()
