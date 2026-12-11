"""Native GBP swap pricing, quote bootstraps, exposure, CVA/DVA and sensitivity.

No XML/CSV data, no QuantLib handles in the caller's API. The numbers are
constructed historical-date examples, not live quotes or certified ORE
comparisons. Ask how much a fixed-payer swap is worth, how its future
unsecured exposures drive bilateral static-credit CVA/DVA, and how a 1bp
market quote change affects today's NPV. Model parameters are illustrative
and frozen, not calibrated; no CSA, funding or XVA Greeks are requested.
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
    discount = NativeCurveRecipe(
        curve_id=discount_id,
        currency="GBP",
        quotes=tuple(
            DepositQuote(
                quote_id=f"deposit-{tenor}", rate=rate, tenor=tenor,
                settlement_days=0, calendar="UK", convention="MF",
                end_of_month=False, day_count="ACT/365F",
            )
            for tenor, rate in (("3M", .03), ("1Y", .032), ("3Y", .036), ("5Y", .04))
        ),
        day_count="ACT/360",
    )
    projection = NativeCurveRecipe(
        curve_id=projection_id,
        currency="GBP",
        quotes=(
            DepositQuote(
                quote_id="deposit-3M", rate=.04, tenor="3M", settlement_days=0,
                calendar="UK", convention="MF", end_of_month=False, day_count="ACT/365F",
            ),
            SwapRateQuote(
                quote_id="swap-2Y", rate=.043, tenor="2Y", settlement_days=0,
                calendar="UK", convention="MF", end_of_month=False,
                fixed_tenor="1Y", fixed_day_count="ACT/365F", index_name=index,
                float_convention="MF",
            ),
            SwapRateQuote(
                quote_id="swap-4Y", rate=.046, tenor="4Y", settlement_days=0,
                calendar="UK", convention="MF", end_of_month=False,
                fixed_tenor="1Y", fixed_day_count="ACT/365F", index_name=index,
                float_convention="MF",
            ),
        ),
        day_count="ACT/365F",
        discount_curve_id=discount_id,
    )
    market = MarketInputs(
        asof=asof, curves=(discount, projection), fixings={},
        provenance="constructed GBP quotes",
    )
    mapping = MarketConfiguration(
        configuration_id="native-example", discount_curves={"GBP": discount_id},
        projection_curves={index: projection_id},
    )
    swap = Swap(
        trade_id="swap-01", counterparty="counterparty", netting_set="netting-set",
        legs=(
            SwapLeg(
                payer=True, currency="GBP", notional=1_000_000, leg_type="fixed",
                start=start, end=maturity, tenor="1Y", calendar="UK",
                convention="MF", term_convention="MF", day_count="ACT/365F",
                fixed_rate=.042,
            ),
            SwapLeg(
                payer=False, currency="GBP", notional=1_000_000, leg_type="float",
                start=start, end=maturity, tenor="3M", calendar="UK",
                convention="MF", term_convention="MF", day_count="ACT/365F",
                index=index, fixing_days_explicit=False,
            ),
        ),
    )
    # The process clock is deliberately distinct from model and curve clocks.
    model = ModelConfiguration(
        rate_parameters={
            "GBP": LGMParams.constant(
                alpha=.01, kappa=.03, model_reference_date=asof,
                model_day_counter="ACT/360",
            )
        },
        model_discount_curves={"GBP": discount_id},
        currencies=("GBP",), fx_factors=(), correlation=((1.,),),
        measure_currency="GBP", process_clock="ACT/ACT",
    )
    # Contractual fixing and payment dates are added to the simulation grid.
    observation_dates = (asof, date(2024, 6, 1), date(2024, 9, 1),
                         date(2025, 1, 1), date(2025, 6, 1), date(2026, 1, 1), maturity)
    scenario = NativeScenarioConfiguration(observation_dates=observation_dates, path_count=512, seed=42)
    horizon = date(2028, 6, 1)
    counterparty = HazardRateNodes(obligor="counterparty", reference_date=asof, day_counter="ACT/365F",
        dates=(asof, horizon), rates=(.03, .03), extrapolation="error",
        provenance="constructed counterparty hazard")
    own = HazardRateNodes(obligor="own", reference_date=asof, day_counter="ACT/360",
        dates=(asof, horizon), rates=(.02, .02), extrapolation="error", provenance="constructed own hazard")
    credit = NativeCreditConfiguration(netting_sets=(
        NativeNettingCredit(netting_set="netting-set", counterparty="counterparty",
            counterparty_curve=counterparty, own_curve=own, counterparty_recovery=.4, own_recovery=.4),
    ))
    risk = NativeSensitivityConfiguration(shifts=(
        ShiftSpec(key=native_quote_factor(curve_id=discount_id, quote_id="deposit-3Y"), size=.0001),
        ShiftSpec(key=native_quote_factor(curve_id=projection_id, quote_id="swap-2Y"), size=.0001),
    ))
    result = run(request=AnalyticsRequest(
        context=ValuationContext(asof=asof, base_currency="GBP"), portfolio=Portfolio(trades=(swap,)),
        market=market, market_configuration=mapping,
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
