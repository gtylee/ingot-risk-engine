"""One GBP/USD LGM path grid for bonds, a swap and a deliverable FX forward.

Constructed historical-date inputs only: no live prices, issuer-default
model, ORE XML, native ORE outputs or claim of ORE portfolio parity.
"""
from dataclasses import replace
from datetime import date

from ingot import (
    BondContract, BondExposureAttribution, DatedCurve, FXForward,
    MarketConfiguration, MarketInputs, MixedAssetLgmRequest, ModelConfiguration,
    NativeCreditConfiguration, NativeNettingCredit, NativeScenarioConfiguration,
    Portfolio, ScheduleTerms, Swap, SwapLeg, ValuationContext, run_mixed_asset_lgm,
)
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams


def build_request() -> MixedAssetLgmRequest:
    asof = date(2016, 2, 5)
    horizon = date(2021, 2, 5)
    start, end = date(2016, 4, 4), date(2018, 4, 4)

    curves = (
        DatedCurve(curve_id="GBP-discount", currency="GBP",
            knots=((asof, 1.), (date(2018, 2, 5), .965), (horizon, .89)),
            day_count="A360"),
        DatedCurve(curve_id="GBP-projection", currency="GBP",
            knots=((asof, 1.), (date(2018, 2, 5), .951), (horizon, .87)),
            day_count="A365F"),
        DatedCurve(curve_id="USD-discount", currency="USD",
            knots=((asof, 1.), (date(2018, 2, 5), .952), (horizon, .85)),
            day_count="A365F"),
    )
    market = MarketInputs(asof=asof, curves=curves, fixings={},
        provenance="synthetic dated GBP/USD example")
    discount_roles = {"GBP": "GBP-discount", "USD": "USD-discount"}
    config = MarketConfiguration(configuration_id="mixed-bond-example",
        discount_curves=discount_roles,
        projection_curves={"GBP-LIBOR-3M": "GBP-projection"})

    # Dealer-A is the derivative counterparty. Neither cash security
    # identifier below defines a legal counterparty or a netting set.
    swap = Swap(trade_id="GBP-swap", counterparty="Dealer-A", netting_set="Dealer-A-unsecured",
        legs=(
            SwapLeg(payer=True, currency="GBP", notional=1_000_000., leg_type="fixed",
                start=start, end=end, tenor="1Y", calendar="UK",
                convention="MF", term_convention="MF", day_count="A365F", fixed_rate=.026),
            SwapLeg(payer=False, currency="GBP", notional=1_000_000., leg_type="float",
                start=start, end=end, tenor="3M", calendar="UK",
                convention="MF", term_convention="MF", day_count="A365F",
                index="GBP-LIBOR-3M", spread=.001, fixing_days_explicit=False),
        ))
    forward = FXForward(trade_id="USD-forward", counterparty="Dealer-A",
        netting_set="Dealer-A-unsecured", maturity=date(2017, 9, 7),
        bought_currency="USD", bought_amount=500_000.,
        sold_currency="GBP", sold_amount=345_000.)

    # An already-issued, fixed-coupon USD investment position.
    issue, maturity = date(2015, 10, 5), date(2018, 10, 5)
    coupon = ScheduleTerms(start=issue, end=maturity, tenor="6M", calendar="US",
        convention="MF", term_convention="MF", rule="Forward", end_of_month=False,
        payment_lag=0, payment_calendar="US", payment_convention="MF",
        coupon_day_count="A365F", notional=250_000., payer=False, fixed_rate=.035)
    holding = BondContract(trade_id="USD-investment-holding", security_id="Synthetic-Issuer-U-01",
        currency="USD", issue_date=issue, maturity_date=maturity, settlement_days=2,
        settlement_calendar="US", face_amount=250_000., holdings=2.,
        reference_curve_id="USD-discount", coupon_terms=coupon)

    # Separate signed bond mark included ONLY in an explicit hypothetical
    # source-envelope comparison. This is not a contractual exposure to
    # the security issuer (or to Dealer-A).
    envelope_bond = BondContract(trade_id="GBP-envelope-holding", security_id="Synthetic-Issuer-G-02",
        currency="GBP", issue_date=issue, maturity_date=date(2018, 1, 8), settlement_days=2,
        settlement_calendar="UK", face_amount=100_000., holdings=-1.,
        reference_curve_id="GBP-discount")
    attributions = (
        BondExposureAttribution(trade_id=holding.trade_id, purpose="holding_sleeve",
            sleeve_id="investment-book", provenance="explicit owned position"),
        BondExposureAttribution(trade_id=envelope_bond.trade_id, purpose="ore_envelope_validation",
            counterparty="Source-Report-CPTY", netting_set="Source-Report-Net",
            provenance="constructed hypothetical ORE source envelope; no legal funding contract"),
    )

    model = ModelConfiguration(
        rate_parameters={
            "GBP": LGMParams.constant(.012, .03, model_reference_date=asof,
                                      model_day_counter="A360"),
            "USD": LGMParams.constant(.014, .025, model_reference_date=asof,
                                      model_day_counter="A365F"),
        },
        model_discount_curves=discount_roles, currencies=("GBP", "USD"),
        fx_factors=(FxLgmFactor(base_currency="USD", quote_currency="GBP",
                               sigma_times=(), sigma_values=(.12,)),),
        correlation=((1., .25, -.15), (.25, 1., .35), (-.15, .35, 1.)),
        measure_currency="GBP", process_clock="ACT/ACT")
    spot = FxSpotQuote(base_currency="USD", quote_currency="GBP", rate=.69,
                       provenance="synthetic pounds per dollar", asof=asof)
    scenario = NativeScenarioConfiguration(
        observation_dates=(asof, date(2016, 10, 5), date(2017, 10, 5),
                           date(2018, 10, 5), date(2019, 1, 7)),
        path_count=256, seed=42)

    own = HazardRateNodes(obligor="Our-firm", reference_date=asof, day_counter="A360",
        dates=(asof, horizon), rates=(.02, .02), extrapolation="error",
        provenance="synthetic own hazard")
    dealer = HazardRateNodes(obligor="Dealer-A", reference_date=asof, day_counter="A365F",
        dates=(asof, horizon), rates=(.03, .03), extrapolation="error",
        provenance="synthetic derivative counterparty hazard")
    source_cp = HazardRateNodes(obligor="Source-Report-CPTY", reference_date=asof,
        day_counter="A365F", dates=(asof, horizon), rates=(.04, .04),
        extrapolation="error", provenance="synthetic source-envelope hazard")
    dealer_credit = NativeNettingCredit(netting_set="Dealer-A-unsecured", counterparty="Dealer-A",
        counterparty_curve=dealer, own_curve=own, counterparty_recovery=.4, own_recovery=.4)
    envelope_net_credit = NativeNettingCredit(netting_set="Source-Report-Net",
        counterparty="Source-Report-CPTY", counterparty_curve=source_cp, own_curve=own,
        counterparty_recovery=.4, own_recovery=.4)
    # Explicitly cover BOTH dealer and source-envelope nets in the
    # independent comparator. Never infer a credit curve from security ID.
    derivative_credit = NativeCreditConfiguration(netting_sets=(dealer_credit,))
    envelope_credit = NativeCreditConfiguration(netting_sets=(dealer_credit, envelope_net_credit))

    return MixedAssetLgmRequest(
        context=ValuationContext(asof=asof, base_currency="GBP"),
        portfolio=Portfolio(trades=(swap, forward, holding, envelope_bond)),
        market=market, market_configuration=config, model=model, scenario=scenario,
        spots=(spot,), bond_attributions=attributions,
        derivative_credit=derivative_credit, envelope_credit=envelope_credit,
    )


def main() -> None:
    request = build_request()
    result = run_mixed_asset_lgm(request=request)
    print(f"One grid: {len(result.paths.grid.calendar_dates)} dates; "
          f"{len(result.paths.path_ids)} paths; {result.paths.base_currency} reporting")
    print("Ordinary derivative XVA (GBP):")
    for key, value in result.derivative_xva.by_netting_set.items():
        print(f"  {key}: CVA {value.cva:,.2f}; DVA {value.dva:,.2f}")
    print("Signed bond marks at valuation date (GBP):")
    for trade_id, marks in zip(result.bond_marks.trade_ids, result.bond_marks.marks.array):
        print(f"  {trade_id}: {marks[0, 0]:,.2f}")
    sleeve = result.holding_sleeves["investment-book"]
    print(f"Holding sleeve initial mean: {sleeve.mean[0]:,.2f}")
    print("Source-envelope validation only (GBP; NOT contractual counterparty XVA):")
    for key, value in result.envelope_xva.by_netting_set.items():
        print(f"  {key}: CVA {value.cva:,.2f}; DVA {value.dva:,.2f}")

    # Change just the investment holding, preserving all event dates and
    # the entire scenario market. Both derivative and source-envelope
    # results must be unchanged because the sleeve is outside their nets.
    bumped = replace(request, portfolio=Portfolio(trades=tuple(
        replace(trade, holdings=10 * trade.holdings)
        if trade.trade_id == "USD-investment-holding" else trade
        for trade in request.portfolio.trades)))
    other = run_mixed_asset_lgm(request=bumped)
    assert other.paths.identity == result.paths.identity
    assert other.derivative_xva == result.derivative_xva
    assert other.envelope_xva == result.envelope_xva
    print("10x investment holding: both XVA results unchanged on the same grid.")


if __name__ == "__main__":
    main()
