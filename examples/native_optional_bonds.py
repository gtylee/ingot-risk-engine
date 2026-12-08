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
        return DatedCurve(curve_id, ccy, tuple(
            (asof + timedelta(days=d), exp(-rate*d/365)) for d in (0, 365, 730, 1095)))

    # The convertible selects one flat curve for discounting and equity
    # dynamics. Other products may use this same curve without repricing it.
    market = MarketInputs(asof, (
        flat("discount", .03), flat("projection", .038), flat("dividend", .01)),
        {}, "synthetic optional bond portfolio")
    config = MarketConfiguration("portfolio", {ccy: "discount"}, {index: "projection"})
    terms = ScheduleTerms(issue, maturity, "6M", "UK", "F", "F", "Forward",
                          False, 0, "UK", "F", "ACT/365F", 100_000, False, fixed_rate=.04)
    bond = BondContract("bond", "ordinary-security", ccy, issue, maturity,
                        2, "UK", 100_000, 1., "discount", terms)
    callable_bond = CallableBondContract(
        replace(bond, trade_id="callable", security_id="callable-security"),
        (BondExercise(date(2026,4,9), "Call", 100.),))
    convertible_face = 2500.
    convertible_terms = replace(terms, notional=convertible_face, fixed_rate=.03)
    convertible_underlying = BondContract(
        "convertible", "convertible-security", ccy, issue, maturity,
        0, "UK", convertible_face, 3., "discount", convertible_terms)
    conversion_expiry = compile_schedule(convertible_terms)[-1].payment_date
    convertible = ConvertibleBondContract(convertible_underlying, "ExampleEquity", 50.,
                                          conversion_expiry)
    option_expiry = date(2026,4,9)
    option = EquityOptionContract("option", "counterparty", "netting",
                                  convertible.underlying_id, ccy, option_expiry,
                                  "Call", 48., 100.)
    spot = EquitySpotQuote("equity-spot", convertible.underlying_id, ccy, asof, 48.)
    option_vol = EquityBlackVolatilityPoint("option-vol", convertible.underlying_id, ccy,
                                            asof, option_expiry, 48., .20, "ACT/365F")
    convertible_vol = EquityBlackVolatilityPoint("conversion-vol", convertible.underlying_id,
        ccy, asof, conversion_expiry, 48., .22, "ACT/365F")
    equity = NativeEquityMarketSelection("equity", spot, (option_vol, convertible_vol),
                                         "discount", "dividend", "synthetic equity quotes")
    callable_model = NativeCallableBondModelSelection(
        callable_bond.security_id, HullWhiteCallableModel(.03, .01, 256))
    convertible_model = NativeConvertibleSettings(
        "tf-convertible", IssuerCreditSpreadQuote("issuer-spread", convertible.security_id,
            ccy, asof, .015), "conversion-vol", 512, "synthetic issuer spread")
    products = NativeProductMarketInputs(
        bond_security=(NativeBondSecuritySettings(callable_bond.security_id, .002, False),),
        equities=(equity,), callable_models=(callable_model,), convertibles=(convertible_model,))
    start = date(2025,5,12)
    swap = Swap("swap", "counterparty", "netting", (
        SwapLeg(True, ccy, 1e6, "fixed", start, maturity, "1Y", "UK", "MF", "MF",
                "ACT/365F", fixed_rate=.035),
        SwapLeg(False, ccy, 1e6, "float", start, maturity, "3M", "UK", "MF", "MF",
                "ACT/365F", index=index, fixing_days_explicit=False),
    ))
    return AnalyticsRequest(
        ValuationContext(asof, ccy), Portfolio((swap,bond,callable_bond,convertible,option)),
        market, config, product_market=products)


def main():
    result = run(build_request())
    for row in result.pricing.trades:
        print(f"{row.product_type:15} {row.currency} {row.npv:,.2f}")
    print(f"Portfolio GBP NPV {sum(result.pricing.npvs.values()):,.2f}")
    for row in (*result.pricing.callable_bonds, *result.pricing.convertible_bonds):
        print(f"{row.trade_id}: clean {row.clean_price_per100:.4f}, "
              f"dirty {row.dirty_price_per100:.4f}")


if __name__ == "__main__":
    main()
