"""Native GBP swap pricing, quote bootstraps, exposure, CVA/DVA and sensitivity.

No XML/CSV data, no QuantLib handles in the caller's API. The numbers are
constructed examples, not live market quotes or certified ORE comparisons.
"""
from datetime import date

from ingot import (
    AnalyticsRequest, AnalyticsSelection, DepositQuote, MarketConfiguration,
    MarketInputs, ModelConfiguration, NativeCreditConfiguration, NativeCurveRecipe,
    NativeNettingCredit, NativeScenarioConfiguration, NativeSensitivityConfiguration,
    Portfolio, Swap, SwapLeg, SwapRateQuote, ValuationContext,
    native_quote_factor, run,
)
from ingot.credit import HazardRateNodes
from ingot.sensitivity.arithmetic import ShiftSpec
from ingot.simulation.lgm import LGMParams


def main():
    asof, start, maturity = date(2024, 2, 29), date(2024, 4, 2), date(2026, 4, 2)
    discount_id, projection_id = "discount", "libor3m-projection"
    index = "GBP-LIBOR-3M"
    discount = NativeCurveRecipe(discount_id, "GBP", tuple(
        DepositQuote(f"deposit-{tenor}", rate, tenor, 0, "UK", "MF", False, "ACT/365F")
        for tenor, rate in (("3M", .03), ("1Y", .032), ("3Y", .036), ("5Y", .04))),
        "ACT/360")
    projection = NativeCurveRecipe(projection_id, "GBP", (
        DepositQuote("deposit-3M", .04, "3M", 0, "UK", "MF", False, "ACT/365F"),
        SwapRateQuote("swap-2Y", .043, "2Y", 0, "UK", "MF", False,
                      "1Y", "ACT/365F", index, "MF"),
        SwapRateQuote("swap-4Y", .046, "4Y", 0, "UK", "MF", False,
                      "1Y", "ACT/365F", index, "MF"),
    ), "ACT/365F", discount_curve_id=discount_id)
    market = MarketInputs(asof, (discount, projection), {}, "constructed GBP quotes")
    mapping = MarketConfiguration("native-example", {"GBP": discount_id}, {index: projection_id})
    swap = Swap("swap-01", "counterparty", "netting-set", (
        SwapLeg(True, "GBP", 1_000_000, "fixed", start, maturity, "1Y", "UK",
                "MF", "MF", "ACT/365F", fixed_rate=.042),
        SwapLeg(False, "GBP", 1_000_000, "float", start, maturity, "3M", "UK",
                "MF", "MF", "ACT/365F", index=index, fixing_days_explicit=False),
    ))
    model = ModelConfiguration(
        {"GBP": LGMParams.constant(.01, .03, model_reference_date=asof, model_day_counter="ACT/360")},
        {"GBP": discount_id}, ("GBP",), (), ((1.,),), "GBP", "ACT/ACT")
    # Contractual fixing and payment dates are added to the simulation grid.
    observation_dates = (asof, date(2024, 6, 1), date(2024, 9, 1),
                         date(2025, 1, 1), date(2025, 6, 1), date(2026, 1, 1), maturity)
    scenario = NativeScenarioConfiguration(observation_dates, path_count=512, seed=42)
    horizon = date(2028, 6, 1)
    counterparty = HazardRateNodes("counterparty", asof, "ACT/365F",
        (asof, horizon), (.03, .03), "error", "constructed counterparty hazard")
    own = HazardRateNodes("own", asof, "ACT/360",
        (asof, horizon), (.02, .02), "error", "constructed own hazard")
    credit = NativeCreditConfiguration((
        NativeNettingCredit("netting-set", "counterparty", counterparty, own, .4, .4),
    ))
    risk = NativeSensitivityConfiguration((
        ShiftSpec(native_quote_factor(discount_id, "deposit-3Y"), .0001),
        ShiftSpec(native_quote_factor(projection_id, "swap-2Y"), .0001),
    ))
    result = run(AnalyticsRequest(
        ValuationContext(asof, "GBP"), Portfolio((swap,)), market, mapping,
        model=model, scenario=scenario, credit=credit, risk=risk,
        analytics=AnalyticsSelection(pricing=True, simulation=True, exposure=True, xva=True,
                                     sensitivity=True),
    ))
    print(f"GBP NPV: {result.pricing.npvs['swap-01']:,.2f}")
    print("Pillar residuals:")
    for curve in result.market.curve_calibrations:
        print(f"  {curve.curve_id}: {max(abs(p.residual) for p in curve.pillars):.3g}")
    print(f"Grid dates: {len(result.simulation.grid.calendar_dates)}, "
          f"paths: {len(result.simulation.path_ids)}")
    print(f"CVA: {result.xva.cva:,.2f}; DVA: {result.xva.dva:,.2f}")
    print("Raw quote sensitivities (1bp delta and gamma P&L):")
    for factor in result.sensitivity.factors:
        print(f"  {factor.key.qualifier}/{factor.key.coordinate_value('quote')}: "
              f"{factor.delta_pnl:,.2f}, {factor.gamma_pnl:,.2f}")


if __name__ == "__main__":
    main()
