"""Explicit native multicurrency fixed-model rates/FX AAD demonstration.

Run with the optional CPU Torch extra for gradients, or --numpy-only for
the same forward economics without Torch. Inputs are constructed, not live
market quotes. This is not an ORE XML adapter or a recalibration sensitivity.
"""
import argparse
from datetime import date

import numpy as np

from ingot import (
    DatedCurve, FXForward, MarketConfiguration, MarketInputs,
    ModelConfiguration, NativeCreditConfiguration, NativeNettingCredit,
    NativeScenarioConfiguration, Portfolio, Swap, SwapLeg, ValuationContext,
)
from ingot.aad_lgm_cross_currency import (
    CrossCurrencyLgmRequest, PreparedCrossCurrencyLgm, SparseLgmForwardCpu,
    differentiate_sparse_lgm_xva, run_cross_currency_lgm,
)
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.numerical.backend import NumericalBackend
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams


def build_request():
    asof = date(2024, 2, 29)
    start, maturity, horizon = date(2024, 4, 2), date(2026, 4, 2), date(2028, 6, 1)

    # Explicit discount and named-index projection roles. No currency
    # defaults or quote recalibration are inferred by this example.
    currencies = ("USD", "GBP")
    market_curves, discounts, projections, parameters, swaps = [], {}, {}, {}, []
    for currency, calendar, index, notional, fixed_rate in (
        ("USD", "US", "USD-LIBOR-3M", 1_000_000, .04),
        ("GBP", "UK", "GBP-LIBOR-3M", 600_000, .038),
    ):
        discount_id, projection_id = f"{currency}-discount", f"{currency}-projection"
        market_curves.extend((
            DatedCurve(curve_id=discount_id, currency=currency,
                knots=((asof, 1.), (date(2025, 6, 1), .96), (horizon, .86)), day_count="ACT/360"),
            DatedCurve(curve_id=projection_id, currency=currency,
                knots=((asof, 1.), (date(2025, 6, 1), .94), (horizon, .83)), day_count="ACT/365F"),
        ))
        discounts[currency] = discount_id
        projections[index] = projection_id
        parameters[currency] = LGMParams.constant(
            alpha=.01, kappa=.03, model_reference_date=asof, model_day_counter="ACT/360",
        )
        swaps.append(Swap(
            trade_id=f"swap-{currency}", counterparty="counterparty", netting_set="net",
            legs=(
                SwapLeg(payer=currency == "USD", currency=currency, notional=notional, leg_type="fixed",
                    start=start,
                    end=maturity, tenor="1Y", calendar=calendar, convention="MF",
                    term_convention="MF", day_count="ACT/365F",
                    fixed_rate=fixed_rate),
                SwapLeg(payer=currency != "USD", currency=currency, notional=notional, leg_type="float",
                    start=start,
                    end=maturity, tenor="3M", calendar=calendar, convention="MF",
                    term_convention="MF", day_count="ACT/365F",
                    index=index, fixing_days_explicit=False),
            ),
        ))

    # GBP/USD means USD quote units for one GBP. The FX factor order
    # follows the foreign currency order after the reporting currency.
    spot = FxSpotQuote(base_currency="GBP", quote_currency="USD", rate=1.27,
        provenance="constructed spot", asof=asof)
    forward = FXForward(
        trade_id="deliverable-fx", counterparty="counterparty", netting_set="net", maturity=date(2025, 10, 7),
        bought_currency="GBP", bought_amount=330_000, sold_currency="USD", sold_amount=422_000,
    )
    model = ModelConfiguration(
        rate_parameters=parameters, model_discount_curves=discounts, currencies=currencies,
        fx_factors=(FxLgmFactor(base_currency="GBP", quote_currency="USD", sigma_times=(),
            sigma_values=(.13,)),),
        correlation=((1., .25, -.15), (.25, 1., .35), (-.15, .35, 1.)),
        measure_currency="USD", process_clock="ACT/ACT",
    )
    scenario = NativeScenarioConfiguration(
        observation_dates=(asof, date(2025, 3, 1), date(2026, 5, 1)), path_count=64, seed=42,
    )
    counterparty = HazardRateNodes(
        obligor="counterparty", reference_date=asof, day_counter="ACT/365F", dates=(asof, horizon),
        rates=(.03, .03),
        extrapolation="error", provenance="constructed counterparty hazard",
    )
    own = HazardRateNodes(
        obligor="own", reference_date=asof, day_counter="ACT/360", dates=(asof, horizon), rates=(.02, .02),
        extrapolation="error", provenance="constructed own hazard",
    )
    credit = NativeCreditConfiguration(netting_sets=(
        NativeNettingCredit(netting_set="net", counterparty="counterparty",
            counterparty_curve=counterparty, own_curve=own, counterparty_recovery=.4, own_recovery=.3),
    ))

    # The opt-in native stochastic request is separate from the default
    # AnalyticsRequest dispatcher. Local swaps and the known FX delivery
    # legs are netted in the reporting currency before exposure clipping.
    return CrossCurrencyLgmRequest(
        context=ValuationContext(asof=asof, base_currency="USD"),
        portfolio=Portfolio(trades=(*swaps, forward)),
        market=MarketInputs(asof=asof, curves=tuple(market_curves), fixings={},
            provenance="constructed native AAD inputs"),
        market_configuration=MarketConfiguration(configuration_id="native-aad-example",
            discount_curves=discounts, projection_curves=projections),
        model=model, scenario=scenario, credit=credit, spots=(spot,),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numpy-only", action="store_true",
        help="Validate native forward economics without the optional Torch dependency")
    args = parser.parse_args()

    request = build_request()
    plan = PreparedCrossCurrencyLgm(request=request, date_block_size=3)
    forward = SparseLgmForwardCpu(
        plan=plan, backend=NumericalBackend.numpy(), path_batch_size=32,
    ).evaluate()
    paths, exposure, xva = run_cross_currency_lgm(request=request)

    # Independent native path pricing is the forward oracle, not input
    # to the graph. Both evaluations use the same explicit model and seed.
    assert paths.identity == plan.scenario_identity
    np.testing.assert_allclose(forward.raw_marks, exposure.raw_cube.marks.array,
        atol=1e-7, rtol=1e-12)
    np.testing.assert_allclose(
        (forward.cva.sum(), forward.dva.sum()), (xva.cva, xva.dva),
        atol=1e-7, rtol=1e-12,
    )
    print(f"USD NPV {forward.npv:,.2f}; CVA {xva.cva:,.2f}; DVA {xva.dva:,.2f}")
    print(f"{len(plan.dates)} event dates; {len(plan.path_ids)} paths; "
          f"{len(plan.factor_values)} physical rates/FX coordinates")
    if args.numpy_only:
        return

    # Frozen-model and credit, common-random-number sensitivities.
    adjoint = differentiate_sparse_lgm_xva(plan=plan, path_batch_size=32)
    np.testing.assert_allclose(
        (adjoint.npv, adjoint.cva, adjoint.dva),
        (forward.npv, xva.cva, xva.dva), atol=1e-7, rtol=1e-12,
    )
    print("USD NPV / CVA / DVA derivative per 1bp physical zero-rate shift:")
    rate_keys = [key for key in plan.risk_axis.keys if key.kind == "ZERO_RATE"]
    for key, npv, cva, dva in zip(
        rate_keys, adjoint.npv_delta_per_bp, adjoint.cva_delta_per_bp,
        adjoint.dva_delta_per_bp, strict=True,
    ):
        print(f"  {key.qualifier} {key.coordinate_value('date')}: "
              f"{npv:,.4f}, {cva:,.4f}, {dva:,.4f}")
    print("USD derivative per full oriented physical FX quote unit:")
    for (key, npv), (_, cva), (_, dva) in zip(
        adjoint.npv_spot_delta_per_unit, adjoint.cva_spot_delta_per_unit,
        adjoint.dva_spot_delta_per_unit, strict=True,
    ):
        print(f"  {key.qualifier}: {npv:,.4f}, {cva:,.4f}, {dva:,.4f}")


if __name__ == "__main__":
    main()
