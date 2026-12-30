"""Build the 41-contract synthetic, source-calibrated ten-currency book.

Run from the repository root with INGOT installed:
    python -m examples.native_ten_currency_calibrated_book
 The source quote and
contract inputs live under tests/fixtures/ten_currency_curves/Input; the
reader-facing construction is shared with the acceptance tests. No ORE
outputs are consumed. The LGM/credit parameters are illustrative, not fitted
to historical volatility or credit observations.
"""
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ingot import (
    DatedCurve, MarketInputs, MarketConfiguration, ModelConfiguration,
    Portfolio, Swap, SwapLeg, FXForward, NativeScenarioConfiguration,
    NativeNettingCredit, NativeCreditConfiguration, IndexConventionRegistry,
)
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.simulation.lgm import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from examples.native_ten_currency_reset_book import make_resettable_ccs_composition

SOURCE = Path(__file__).resolve().parents[1] / "tests/fixtures/ten_currency_curves/Input"


def calibrated_book(*, paths=8, observations=None, source=SOURCE):
    """Return the typed 39-trade request plus two resolved CCS contracts."""
    source_request = read_request(ore_xml=source / "ore.xml")
    snapshot = load_market_snapshot(request=source_request)
    built = build_source_bound_market(request=source_request, snapshot=snapshot)
    asof = source_request.context.asof
    reporting = source_request.context.base_currency
    currencies = (
        reporting,
        *(currency for currency in snapshot.currency_discount_curves if currency != reporting),
    )
    discounts = dict(snapshot.currency_discount_curves)
    projections = dict(snapshot.index_forward_curves)

    # Resolve the named overnight roles from the configured market.
    market_root = ET.parse(source / "todaysmarket.xml").getroot()
    for node in market_root.findall("./IndexForwardingCurves[@id='default']/Index"):
        projections[node.attrib["name"].upper()] = node.text.split("/")[-1]
    registry = IndexConventionRegistry(definitions=snapshot.index_overrides)
    receipt = sha256(repr(tuple(sorted(snapshot.source_sha256.items()))).encode()).hexdigest()

    # Freeze twenty calibrated discount/projection curves as explicit dated nodes.
    selected_curves = [
        *((currency, ref, built.discount_curves[currency])
          for currency, ref in discounts.items()),
        *((index.split("-")[0], ref, built.forwarding_curves[index])
          for index, ref in snapshot.index_forward_curves.items()),
    ]
    curves = tuple(
        DatedCurve(
            curve_id=ref, currency=currency,
            knots=tuple((day.to_date(), float(df)) for day, df in curve.nodes()),
            day_count=curve.dayCounter().name(),
            provenance=f"source-calibrated:{receipt}:{ref}",
        )
        for currency, ref, curve in selected_curves
    )

    # Twenty local term swaps and nine FX forwards from the selected source.
    # Use the contractual FX settlement dates resolved by the source adapter.
    trades = [
        replace(trade, maturity=source_request.fx_settlement_dates[trade.trade_id])
        if isinstance(trade, FXForward) else trade
        for trade in source_request.portfolio
    ]

    # Add one illustrative short OIS per local overnight index.
    for index in projections:
        spec = registry.resolve(index)
        if not spec.overnight:
            continue
        currency = spec.currency
        sample = next(
            trade for trade in trades
            if isinstance(trade, Swap) and trade.legs[0].currency == currency
        )
        base = sample.legs[0]
        # Explicit calendar aliases for these source examples.
        calendar = {"USD": "US-FED", "EUR": "TARGET"}.get(currency, currency)
        terms = dict(
            currency=currency, notional=base.notional,
            start=date(2020, 6, 3), end=date(2020, 8, 20),
            tenor="1M", calendar=calendar, convention="MF",
            term_convention="MF", day_count=spec.day_count,
        )
        trades.append(Swap(
            trade_id=f"OIS-{currency}", counterparty=sample.counterparty,
            netting_set=sample.netting_set,
            legs=(
                SwapLeg(payer=True, leg_type="fixed", fixed_rate=base.fixed_rate, **terms),
                SwapLeg(
                    payer=False, leg_type="float", index=index, spread=.0005,
                    fixing_days_explicit=False, **terms,
                ),
            ),
        ))

    model_params = {
        currency: LGMParams.constant(
            alpha=.01, kappa=.03, model_reference_date=asof,
            model_day_counter="ACT/365F", provenance="manual-calibrated-market-test",
        )
        for currency in currencies
    }
    factors = tuple(
        FxLgmFactor(
            base_currency=currency, quote_currency=reporting,
            sigma_times=(), sigma_values=(.1,),
        )
        for currency in currencies[1:]
    )
    load = np.linspace(-.2, .3, len(currencies)+len(factors))
    corr = np.outer(load, load)+np.diag(1-load**2)
    model = ModelConfiguration(
        rate_parameters=model_params, model_discount_curves=discounts,
        currencies=currencies, fx_factors=factors,
        correlation=tuple(map(tuple, corr)), measure_currency=reporting,
        process_clock="ACT/365F",
    )
    spots = tuple(
        FxSpotQuote(
            base_currency=currency, quote_currency=reporting,
            rate=built.fx_spots_asof[currency, reporting],
            provenance=f"source-calibrated:{receipt}", asof=asof,
        )
        for currency in currencies[1:]
    )

    # Illustrative independent static bilateral credit per legal set.
    horizon = date(2030, 1, 1)
    own = HazardRateNodes(
        obligor="own", reference_date=asof, day_counter="ACT/365F",
        dates=(asof, horizon), rates=(.01, .01),
        extrapolation="error", provenance="synthetic",
    )
    credit = []
    for net, counterparty in sorted({(trade.netting_set, trade.counterparty) for trade in trades}):
        hazard = HazardRateNodes(
            obligor=counterparty, reference_date=asof, day_counter="ACT/365F",
            dates=(asof, horizon), rates=(.02, .02),
            extrapolation="error", provenance="synthetic",
        )
        credit.append(NativeNettingCredit(
            netting_set=net, counterparty=counterparty, counterparty_curve=hazard,
            own_curve=own, counterparty_recovery=.4, own_recovery=.4,
        ))

    request = CrossCurrencyLgmRequest(
        context=source_request.context,
        portfolio=Portfolio(trades=tuple(trades)),
        market=MarketInputs(
            asof=asof, curves=curves, fixings=built.fixings,
            provenance=f"actual calibrated inputs:{receipt}",
            index_conventions=registry,
        ),
        market_configuration=MarketConfiguration(
            configuration_id="source-calibrated-ten-currency",
            discount_curves=discounts, projection_curves=projections,
        ),
        model=model,
        scenario=NativeScenarioConfiguration(
            observation_dates=observations or (
                asof, date(2021, 6, 3), date(2022, 6, 3),
                date(2023, 9, 3), date(2025, 10, 1),
            ),
            path_count=paths, seed=42,
        ),
        credit=NativeCreditConfiguration(netting_sets=tuple(credit)),
        spots=spots,
    )

    # Attach the two explicitly resolved reset contracts to one real source
    # netting set. The other legal net remains distinct.
    return make_resettable_ccs_composition(
        request=request,
        start=date(2020, 6, 3), mid=date(2020, 7, 3), end=date(2020, 8, 5),
        counterparty=trades[0].counterparty, netting_set=trades[0].netting_set,
    )


if __name__ == "__main__":
    # From the repository root: python -m examples.native_ten_currency_calibrated_book
    from ingot.native_ccs_scenarios import run_native_ccs_composition

    composition = calibrated_book(paths=256)
    scenario_paths, exposure, xva = run_native_ccs_composition(composition=composition)
    print(
        f"{len(composition.assignments)} trades, "
        f"{len(scenario_paths.path_ids)} paths, "
        f"{len(exposure.raw_cube.dates)} event dates"
    )
    print(f"CVA: {xva.cva:,.2f} CAD; DVA: {xva.dva:,.2f} CAD")
