"""One native LGM swap valuation cube, independent sampling and measure policies."""
from datetime import date
from math import exp

from ingot import (
    CVA, DVA, EPE, ENE, PFE, DigitalCV, DefensiveImportanceSampling,
    ExposureRequest, DatedCurve, MarketConfiguration, MarketInputs,
    ModelConfiguration, NativeCreditConfiguration, NativeNettingCredit,
    Portfolio, Swap, SwapLeg, ValuationContext, run,
)
from ingot.credit import HazardRateNodes
from ingot.simulation.lgm import LGMParams


def exposure_request(*, paths=512, seed=42, **changes):
    """Synthetic five-year single-currency IRS with independent static credit."""
    asof = date(2024, 2, 29)
    start = date(2024, 4, 2)
    maturity = date(2029, 4, 2)
    end_curve = date(2034, 2, 28)
    currency = "GBP"
    index = "GBP-LIBOR-3M"
    curve_id = "discount"
    projection_id = "projection"
    curves = tuple(
        DatedCurve(
            curve_id=key,
            currency=currency,
            knots=((asof, 1.), (end_curve, exp(-rate * (end_curve-asof).days / 365))),
            day_count="ACT/365F",
        )
        for key, rate in ((curve_id, .03), (projection_id, .035))
    )
    market = MarketInputs(
        asof=asof, curves=curves, fixings={}, provenance="synthetic exposure demonstration",
    )
    mapping = MarketConfiguration(
        configuration_id="exposure-demo",
        discount_curves={currency: curve_id},
        projection_curves={index: projection_id},
    )
    swap = Swap(
        trade_id="payer-irs", counterparty="counterparty", netting_set="legal-netting-set",
        legs=(
            SwapLeg(
                payer=True, currency=currency, notional=1_000_000., leg_type="fixed",
                start=start, end=maturity, tenor="1Y", calendar="UK",
                convention="MF", term_convention="MF", day_count="ACT/365F",
                fixed_rate=.035,
            ),
            SwapLeg(
                payer=False, currency=currency, notional=1_000_000., leg_type="float",
                start=start, end=maturity, tenor="3M", calendar="UK",
                convention="MF", term_convention="MF", day_count="ACT/365F",
                index=index, fixing_days_explicit=False,
            ),
        ),
    )
    model = ModelConfiguration(
        rate_parameters={currency: LGMParams.constant(
            alpha=.015, kappa=.03, model_reference_date=asof, model_day_counter="ACT/365F",
        )},
        model_discount_curves={currency: curve_id},
        currencies=(currency,), fx_factors=(), correlation=((1.,),),
        measure_currency=currency, process_clock="ACT/365F",
    )
    credit = NativeCreditConfiguration(netting_sets=(
        NativeNettingCredit(
            netting_set="legal-netting-set", counterparty="counterparty",
            counterparty_curve=HazardRateNodes(
                obligor="counterparty", reference_date=asof, day_counter="ACT/365F",
                dates=(asof, end_curve), rates=(.025, .025),
                extrapolation="error", provenance="synthetic counterparty",
            ),
            own_curve=HazardRateNodes(
                obligor="own", reference_date=asof, day_counter="ACT/365F",
                dates=(asof, end_curve), rates=(.02, .02),
                extrapolation="error", provenance="synthetic own credit",
            ),
            counterparty_recovery=.4, own_recovery=.4,
        ),
    ))
    inputs = dict(
        context=ValuationContext(asof=asof, base_currency=currency),
        portfolio=Portfolio(trades=(swap,)),
        market=market, market_configuration=mapping, model=model,
        observation_dates=(asof, date(2025, 4, 2), date(2026, 4, 2),
                           date(2027, 4, 2), date(2029, 4, 6)),
        paths=paths, seed=seed, credit=credit,
        measures=(EPE(), ENE(), PFE(quantile=.99, method=DigitalCV()), CVA(), DVA()),
        sampling=DefensiveImportanceSampling(nominal_weight=.5, pilot_paths=128),
    )
    return ExposureRequest(**(inputs | changes))


if __name__ == "__main__":
    result = run(request=exposure_request())
    print("Sampling:", result.sampling.status)
    print("Total exact paths, including pilot:", result.sampling.total_valued_paths)
    print("Production ESS:", round(result.sampling.effective_sample_size))
    profiles = result.by_netting_set["legal-netting-set"]
    for day, epe, ene, pfe in zip(result.observation_dates, profiles.epe,
                                  profiles.ene, profiles.pfe[0].values):
        print(day, f"EPE £{epe:,.2f}; ENE £{ene:,.2f}; PFE £{pfe:,.2f}")
    print(f"CVA £{profiles.cva:,.2f}; DVA £{profiles.dva:,.2f}")
