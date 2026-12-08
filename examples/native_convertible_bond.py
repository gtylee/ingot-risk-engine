"""CRR convertible bond using synthetic, explicitly selected native quotes."""
from datetime import date, timedelta
from math import exp

from ingot.cashflows.schedules import ScheduleTerms, compile_schedule
from ingot.market.convertible_bond import ConvertibleBondMarket, IssuerCreditSpreadQuote
from ingot.market.equity_option import EquityBlackVolatilityPoint, EquitySpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.products.bond_terms import BondContract
from ingot.products.convertible_bond import price_convertible_bond
from ingot.products.convertible_terms import ConvertibleBondContract


def main():
    asof = date(2025, 4, 10)
    issue = date(2024, 4, 9)
    maturity = date(2027, 4, 9)
    currency = "GBP"
    face = 2500.0
    coupons = ScheduleTerms(
        issue, maturity, "6M", "UK", "Following", "Following", "Forward",
        False, 0, "UK", "Following", "ACT/365F", face, False, fixed_rate=0.03)
    bond = BondContract(
        "example-convertible", "example-security", currency, issue, maturity,
        0, "UK", face, 3., "payment-and-equity-rf", coupons)
    expiry = compile_schedule(coupons)[-1].payment_date
    # Each 2500-face bond can convert to 50 underlying shares. The issuer
    # receives no additional exercise payment; the share delivery replaces
    # redemption (and the final coupon under this QL model).
    contract = ConvertibleBondContract(bond, "ExampleEquity", 50., expiry)

    def flat_curve(curve_id, rate):
        return DatedCurve(curve_id, currency, tuple(
            (asof + timedelta(days=d), exp(-rate * d / 365))
            for d in (0, 365, 730, 1095)))

    risk_free = flat_curve("payment-and-equity-rf", 0.03)
    market = ConvertibleBondMarket(
        "example-market",
        EquitySpotQuote("equity-spot", contract.underlying_id, currency, asof, 48.),
        risk_free, risk_free, flat_curve("equity-dividends", 0.01),
        EquityBlackVolatilityPoint("equity-model-vol", contract.underlying_id,
                                   currency, asof, expiry, 48., 0.22, "ACT/365F"),
        IssuerCreditSpreadQuote("issuer-spread", bond.security_id, currency, asof, 0.015),
        "synthetic selected market",
    )
    for steps in (128, 512, 2048):
        result = price_convertible_bond(contract, market, time_steps=steps)
        print(f"{steps:4d} steps: dirty {result.dirty_price_per100:.6f} per 100; "
              f"clean {result.clean_price_per100:.6f}; signed NPV {result.signed_npv:,.2f} {currency}")
    print(f"Contractual face {face:,.2f} {currency}; holdings {bond.holdings:g}")
    print(f"Conversion ratio: {result.conversion_ratio:g} shares per bond "
          f"({result.conversion_ratio_per100:g} shares per 100 face)")
    print(f"Market identity: {result.market.source_identity}")


if __name__ == "__main__":
    main()
