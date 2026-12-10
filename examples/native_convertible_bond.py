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
        start=issue, end=maturity, tenor="6M", calendar="UK", convention="Following",
        term_convention="Following", rule="Forward",
        end_of_month=False, payment_lag=0, payment_calendar="UK", payment_convention="Following",
        coupon_day_count="ACT/365F", notional=face, payer=False, fixed_rate=0.03)
    bond = BondContract(
        trade_id="example-convertible", security_id="example-security", currency=currency,
        issue_date=issue, maturity_date=maturity,
        settlement_days=0, settlement_calendar="UK", face_amount=face, holdings=3.,
        reference_curve_id="payment-and-equity-rf", coupon_terms=coupons)
    expiry = compile_schedule(terms=coupons)[-1].payment_date
    # Each 2500-face bond can convert to 50 underlying shares. The issuer
    # receives no additional exercise payment; the share delivery replaces
    # redemption (and the final coupon under this QL model).
    contract = ConvertibleBondContract(bond=bond, underlying_id="ExampleEquity", conversion_ratio=50.,
        exercise_date=expiry)

    def flat_curve(curve_id, rate):
        return DatedCurve(curve_id=curve_id, currency=currency, knots=tuple(
            (asof + timedelta(days=d), exp(-rate * d / 365))
            for d in (0, 365, 730, 1095)))

    risk_free = flat_curve("payment-and-equity-rf", 0.03)
    market = ConvertibleBondMarket(
        configuration_id="example-market",
        spot=EquitySpotQuote(quote_id="equity-spot", underlying_id=contract.underlying_id,
            currency=currency, asof=asof, value=48.),
        discount_curve=risk_free, equity_risk_free_curve=risk_free,
        dividend_curve=flat_curve("equity-dividends", 0.01),
        volatility=EquityBlackVolatilityPoint(quote_id="equity-model-vol",
            underlying_id=contract.underlying_id,
            currency=currency, asof=asof, expiry=expiry, strike=48.,
            volatility=0.22, day_count="ACT/365F"),
        issuer_spread=IssuerCreditSpreadQuote(quote_id="issuer-spread", security_id=bond.security_id,
            currency=currency, asof=asof, spread=0.015),
        provenance="synthetic selected market",
    )
    for steps in (128, 512, 2048):
        result = price_convertible_bond(contract=contract, market=market, time_steps=steps)
        print(f"{steps:4d} steps: dirty {result.dirty_price_per100:.6f} per 100; "
              f"clean {result.clean_price_per100:.6f}; signed NPV {result.signed_npv:,.2f} {currency}")
    print(f"Contractual face {face:,.2f} {currency}; holdings {bond.holdings:g}")
    print(f"Conversion ratio: {result.conversion_ratio:g} shares per bond "
          f"({result.conversion_ratio_per100:g} shares per 100 face)")
    print(f"Market identity: {result.market.source_identity}")


if __name__ == "__main__":
    main()
