"""One named dealer defaults under two explicit EUR/USD market scenarios.

Constructed data, not a probability forecast or CVA. All marks are actually
repriced using the existing resolved deliverable-FX pricing kernel. No
simulation model, default probability, hazard curve or ORE XML is required.
"""
from datetime import date
from math import isclose

from ingot import DatedCurve, FXForward, MarketConfiguration, MarketInputs, ValuationContext
from ingot.cashflows.resolved_linear_npv import prepare_fx_forward_npv
from ingot.exposure.conditional_default import (
    ConditionalDefaultNettingTerms, ConditionalStressMarket, NamedDefaultStressRequest,
    run_named_default_stress,
)
from ingot.exposure.kernels import NumerairePaths, TradeMarkCube
from ingot.exposure.native import CounterpartyMarkAssignment
from ingot.market.fx_spot import FxSpotQuote
from ingot.market_graph.cache import stable_digest
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.resolved_fx_forward import evaluate_fx_forward_npv
from ingot.scenario_identity import ScenarioIdentity


def build_request() -> NamedDefaultStressRequest:
    default = date(2025, 1, 2)
    maturity = date(2025, 7, 2)
    context = ValuationContext(asof=default, base_currency="USD")
    trades = (
        FXForward(trade_id="buy-eur", counterparty="Dealer A", netting_set="ISDA-1",
                  maturity=maturity, bought_currency="EUR", bought_amount=1_000_000.,
                  sold_currency="USD", sold_amount=1_100_000.),
        FXForward(trade_id="sell-eur", counterparty="Dealer A", netting_set="ISDA-1",
                  maturity=maturity, bought_currency="USD", bought_amount=640_000.,
                  sold_currency="EUR", sold_amount=600_000.),
    )
    market = MarketInputs(
        asof=default,
        curves=(
            DatedCurve(curve_id="eur-discount", currency="EUR",
                       knots=((default, 1.), (maturity, .99))),
            DatedCurve(curve_id="usd-discount", currency="USD",
                       knots=((default, 1.), (maturity, .98))),
        ),
        fixings={}, provenance="explicit synthetic scenario discount nodes",
    )
    config = MarketConfiguration(
        configuration_id="explicit-fx-stress",
        discount_curves={"EUR": "eur-discount", "USD": "usd-discount"},
        projection_curves={},
    )
    spots = (
        FxSpotQuote(base_currency="EUR", quote_currency="USD", rate=1.20,
                    asof=default, provenance="hypothetical EUR-up shock"),
        FxSpotQuote(base_currency="EUR", quote_currency="USD", rate=1.05,
                    asof=default, provenance="hypothetical EUR-down shock"),
    )

    # Reprice each trade under each shocked market; same explicit contractual
    # delivery date and selected discount curves, no stochastic model.
    plans = tuple(tuple(
        prepare_fx_forward_npv(trade, context, market, config,
                               settlement_date=trade.maturity, spot=spot)
        for spot in spots) for trade in trades)
    backend = NumericalBackend.numpy()
    marks = tuple(tuple((float(evaluate_fx_forward_npv(plan, backend=backend)),)
                        for plan in pair) for pair in plans)

    # Check both cashflow legs independently from the supplied maturity DFs.
    expected = ((110_000., -38_500.), (-85_600., 3_500.))
    for actual, hand in zip(marks, expected, strict=True):
        assert all(isclose(path[0], value, rel_tol=0., abs_tol=1e-7)
                   for path, value in zip(actual, hand, strict=True))

    # This is a coherent explicit conditional scenario axis, not an LGM run.
    # Its fingerprint covers contracts, actual source curve selections,
    # exact spot values, ordered scenarios and valuation convention.
    source = stable_digest((context, trades, market, config, spots,
                            "resolved-deliverable-fx-at-default"))
    paths = ("EUR-up", "EUR-down")
    identity = ScenarioIdentity(
        run_id=source, base_currency="USD", measure_currency="USD",
        measure="conditional_stress_assumptions", clock_reference_date=default,
        day_counter="ACT/365F", path_ids=paths,
    )
    raw = TradeMarkCube(
        trade_ids=tuple(t.trade_id for t in trades), dates=(default,), marks=marks,
        currency=context.base_currency, clock_id=identity.day_counter,
        path_ids=paths, identity=identity,
    )
    numeraires = NumerairePaths(
        dates=(default,), values=((1.,), (1.,)), clock_id=identity.day_counter,
        path_ids=paths, identity=identity,
    )
    return NamedDefaultStressRequest(
        counterparty="Dealer A", default_date=default, closeout_date=default,
        market=ConditionalStressMarket(
            shock_id="two hypothetical spot levels at named default",
            source_provenance="native resolved FX forward repricing and hand PV check",
            external_repricing_digest=source, repriced_marks=raw, numeraires=numeraires,
        ),
        assignments=tuple(CounterpartyMarkAssignment(
            trade_id=t.trade_id, netting_set=t.netting_set, counterparty=t.counterparty,
        ) for t in trades),
        netting_terms=(ConditionalDefaultNettingTerms(
            netting_set="ISDA-1", provenance="explicit no-CSA assumption",
        ),),
        lgd=.6,
    )


if __name__ == "__main__":
    request = build_request()
    result = run_named_default_stress(request)
    net = result.by_netting_set["ISDA-1"]
    for i, name in enumerate(result.path_weights.path_ids):
        print(f"{name:10s}: signed closeout USD {net.raw_closeout.raw_exposure[0][i]:12,.2f}, "
              f"loss USD {result.loss_at_closeout[i]:10,.2f}")
    print(f"Conditional expected loss: USD {result.conditional_expected_deflated_loss:,.2f}")
    assert isclose(result.conditional_expected_deflated_loss, 7_320., rel_tol=0., abs_tol=1e-7)
