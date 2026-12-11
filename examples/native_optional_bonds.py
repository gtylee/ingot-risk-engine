"""Mixed native portfolio including discrete callable and European convertible bonds.

All inputs are synthetic. The callable is a Hull-White tree demonstration;
the convertible is a bounded Tsiveriotis-Fernandes CRR demonstration.
"""
from datetime import date, timedelta
from dataclasses import replace
from math import exp

from ingot import (
    AnalyticsRequest, BondContract, BondExercise, CallableBondContract,
    ConvertibleBondContract, DatedCurve, EquityBlackVolatilityPoint,
    EquityOptionContract, EquitySpotQuote, HullWhiteCallableModel,
    IssuerCreditSpreadQuote, MarketConfiguration, MarketInputs,
    NativeBondSecuritySettings, NativeCallableBondModelSelection,
    NativeConvertibleSettings, NativeEquityMarketSelection, NativeProductMarketInputs,
    Portfolio, Swap, SwapLeg, ValuationContext, run,
)
from ingot.cashflows.schedules import ScheduleTerms, compile_schedule


def build_request():
    asof, issue, maturity = date(2025, 4, 10), date(2024, 4, 9), date(2027, 4, 9)
    ccy, index = "GBP", "GBP-LIBOR-3M"

    def flat(curve_id, rate):
        return DatedCurve(curve_id=curve_id, currency=ccy, knots=tuple(
            (asof + timedelta(days=d), exp(-rate*d/365)) for d in (0, 365, 730, 1095)))

    # The convertible selects one flat curve for discounting and equity
    # dynamics. Other products may use this same curve without repricing it.
    market = MarketInputs(asof=asof, curves=(
        flat("discount", .03), flat("projection", .038), flat("dividend", .01)),
        fixings={}, provenance="synthetic optional bond portfolio")
    config = MarketConfiguration(configuration_id="portfolio", discount_curves={ccy: "discount"},
        projection_curves={index: "projection"})
    terms = ScheduleTerms(start=issue, end=maturity, tenor="6M", calendar="UK", convention="F",
        term_convention="F", rule="Forward",
        end_of_month=False, payment_lag=0, payment_calendar="UK",
        payment_convention="F", coupon_day_count="ACT/365F", notional=100_000,
        payer=False, fixed_rate=.04)
    bond = BondContract(trade_id="bond", security_id="ordinary-security", currency=ccy, issue_date=issue,
        maturity_date=maturity,
        settlement_days=2, settlement_calendar="UK", face_amount=100_000, holdings=1.,
        reference_curve_id="discount", coupon_terms=terms)
    callable_bond = CallableBondContract(
        bond=replace(bond, trade_id="callable", security_id="callable-security"),
        exercises=(BondExercise(exercise_date=date(2026,4,9), exercise_type="Call", price_per100=100.),))
    convertible_face = 2500.
    convertible_terms = replace(terms, notional=convertible_face, fixed_rate=.03)
    convertible_underlying = BondContract(
        trade_id="convertible", security_id="convertible-security", currency=ccy, issue_date=issue,
        maturity_date=maturity,
        settlement_days=0, settlement_calendar="UK", face_amount=convertible_face, holdings=3.,
        reference_curve_id="discount", coupon_terms=convertible_terms)
    conversion_expiry = compile_schedule(terms=convertible_terms)[-1].payment_date
    convertible = ConvertibleBondContract(bond=convertible_underlying, underlying_id="ExampleEquity",
        conversion_ratio=50.,
        exercise_date=conversion_expiry)
    option_expiry = date(2026,4,9)
    option = EquityOptionContract(trade_id="option", counterparty="counterparty", netting_set="netting",
        underlying_id=convertible.underlying_id, currency=ccy, expiry=option_expiry,
        option_type="Call", strike=48., quantity=100.)
    spot = EquitySpotQuote(quote_id="equity-spot", underlying_id=convertible.underlying_id, currency=ccy,
        asof=asof, value=48.)
    option_vol = EquityBlackVolatilityPoint(quote_id="option-vol",
        underlying_id=convertible.underlying_id, currency=ccy,
        asof=asof, expiry=option_expiry, strike=48., volatility=.20,
        day_count="ACT/365F")
    convertible_vol = EquityBlackVolatilityPoint(quote_id="conversion-vol",
        underlying_id=convertible.underlying_id,
        currency=ccy, asof=asof, expiry=conversion_expiry, strike=48., volatility=.22, day_count="ACT/365F")
    equity = NativeEquityMarketSelection(configuration_id="equity", spot=spot,
        volatility_points=(option_vol, convertible_vol),
        discount_curve_id="discount", dividend_curve_id="dividend",
        provenance="synthetic equity quotes")
    callable_model = NativeCallableBondModelSelection(
        security_id=callable_bond.security_id,
        model=HullWhiteCallableModel(mean_reversion=.03, volatility=.01, time_steps=256))
    convertible_model = NativeConvertibleSettings(
        configuration_id="tf-convertible",
        issuer_spread=IssuerCreditSpreadQuote(quote_id="issuer-spread", security_id=convertible.security_id,
            currency=ccy, asof=asof, spread=.015), volatility_quote_id="conversion-vol", time_steps=512,
        provenance="synthetic issuer spread")
    products = NativeProductMarketInputs(
        bond_security=(NativeBondSecuritySettings(security_id=callable_bond.security_id,
            security_spread=.002, spread_on_income_curve=False),),
        equities=(equity,), callable_models=(callable_model,), convertibles=(convertible_model,))
    start = date(2025,5,12)
    swap = Swap(trade_id="swap", counterparty="counterparty", netting_set="netting", legs=(
        SwapLeg(payer=True, currency=ccy, notional=1e6, leg_type="fixed", start=start, end=maturity,
            tenor="1Y", calendar="UK", convention="MF", term_convention="MF",
            day_count="ACT/365F", fixed_rate=.035),
        SwapLeg(payer=False, currency=ccy, notional=1e6, leg_type="float", start=start, end=maturity,
            tenor="3M", calendar="UK", convention="MF", term_convention="MF",
            day_count="ACT/365F", index=index, fixing_days_explicit=False),
    ))
    return AnalyticsRequest(
        context=ValuationContext(asof=asof, base_currency=ccy),
        portfolio=Portfolio(trades=(swap,bond,callable_bond,convertible,option)),
        market=market, market_configuration=config, product_market=products)


def main():
    result = run(request=build_request())
    for row in result.pricing.trades:
        print(f"{row.product_type:15} {row.currency} {row.npv:,.2f}")
    print(f"Portfolio GBP NPV {sum(result.pricing.npvs.values()):,.2f}")
    for row in (*result.pricing.callable_bonds, *result.pricing.convertible_bonds):
        print(f"{row.trade_id}: clean {row.clean_price_per100:.4f}, "
              f"dirty {row.dirty_price_per100:.4f}")


if __name__ == "__main__":
    main()
