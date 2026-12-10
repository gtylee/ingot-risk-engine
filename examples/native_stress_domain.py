"""Compile readable stress limits and evaluate a small exact candidate set."""
from datetime import date
from dataclasses import dataclass

import numpy as np

from ingot import (
    DatedCurve, FXForward, MarketConfiguration, MarketInputs, Portfolio,
    Swap, SwapLeg, ValuationContext,
)
from ingot.market.fx_spot import FxSpotQuote
from ingot.risk_factors.native_keys import native_zero_node_factor
from ingot.stress import (
    BasisPoints, Percent, RatesLimit, FxLimit, StressFactorMetadata,
    HistoricalDependence, JointStressConstraint, StressDomain,
    StressCandidate, StressObjective, prepare_batched_stress_market,
    search_batched_stress_candidates,
)


@dataclass(frozen=True)
class LinearStressFixture:
    """Synthetic inputs shared by the standalone example and notebook."""
    book: Portfolio
    prepared: object
    dependence: HistoricalDependence
    slope: JointStressConstraint
    short: object
    long: object
    domain: StressDomain


def build():
    """Construct the teaching market explicitly; importing is side-effect free."""
    asof = date(2025, 1, 2)
    two_year = date(2027, 1, 2)
    ten_year = date(2035, 1, 2)

    swap = Swap(
        trade_id="usd-payer", counterparty="CP", netting_set="NET",
        legs=(
            SwapLeg(
                payer=True, currency="USD", notional=1_000_000,
                leg_type="fixed", start=date(2025, 4, 2), end=date(2030, 1, 2),
                tenor="1Y", calendar="US", convention="MF",
                term_convention="MF", day_count="A360", fixed_rate=0.03,
            ),
            SwapLeg(
                payer=False, currency="USD", notional=1_000_000,
                leg_type="float", start=date(2025, 4, 2), end=date(2030, 1, 2),
                tenor="3M", calendar="US", convention="MF",
                term_convention="MF", day_count="A360", index="USD-LIBOR-3M",
            ),
        ),
    )
    forward = FXForward(
        trade_id="buy-jpy", counterparty="CP", netting_set="NET",
        maturity=date(2026, 7, 2), bought_currency="JPY", bought_amount=150_000_000,
        sold_currency="USD", sold_amount=1_000_000,
    )
    book = Portfolio(trades=(swap, forward))

    market_inputs = MarketInputs(
        asof=asof,
        curves=(
            DatedCurve(curve_id="usd-discount", currency="USD",
                knots=((asof, 1.), (two_year, .94), (ten_year, .74))),
            DatedCurve(curve_id="usd-projection", currency="USD",
                knots=((asof, 1.), (two_year, .92), (ten_year, .70))),
            DatedCurve(curve_id="jpy-discount", currency="JPY",
                knots=((asof, 1.), (two_year, .99), (ten_year, .90))),
        ),
        fixings={}, provenance="synthetic explicit dated curve knots",
    )
    configuration = MarketConfiguration(
        configuration_id="stress-demo",
        discount_curves={"USD": "usd-discount", "JPY": "jpy-discount"},
        projection_curves={"USD-LIBOR-3M": "usd-projection"},
    )
    spot = FxSpotQuote(
        base_currency="USD", quote_currency="JPY", rate=150.,
        provenance="synthetic USD/JPY spot", asof=asof,
    )

    # Named tenors are actual source metadata, not guessed from calendar dates.
    metadata = {
        native_zero_node_factor(curve_id=curve.curve_id, pillar=pillar): StressFactorMetadata(tenor=tenor)
        for curve in market_inputs.curves
        for pillar, tenor in ((two_year, "2Y"), (ten_year, "10Y"))
    }
    prepared = prepare_batched_stress_market(
        portfolio=book, context=ValuationContext(asof=asof, base_currency="USD"),
        market_inputs=market_inputs, market_configuration=configuration,
        spots=(spot,), metadata=metadata,
    )
    market = prepared.market

    # Synthetic movements illustrate the explicit dependence contract. They
    # are not real market history, and the radius is not a probability.
    units = tuple("percent" if key.kind == "FX_SPOT" else "basis_points"
                  for key in market.risk_axis.keys)
    scales = np.array([4. if unit == "percent" else 35. for unit in units])
    movements = np.random.default_rng(42).normal(size=(500, len(units))) * scales
    dependence = HistoricalDependence.from_history(
        risk_axis=market.risk_axis, coordinate_units=units,
        observations=movements, radius=4.,
        provenance="synthetic demonstration movements, seed 42",
    )

    short = native_zero_node_factor(curve_id="usd-discount", pillar=two_year)
    long = native_zero_node_factor(curve_id="usd-discount", pillar=ten_year)
    slope = JointStressConstraint(
        name="USD discount curve slope change",
        coefficients={short: -1., long: 1.},
        units={short: "basis_points", long: "basis_points"},
        lower=-50., upper=75.,
    )

    # Domain and search are separate. Specific selectors override only their
    # general parent, not an unrelated intersecting selector.
    domain = StressDomain.from_portfolio(
        portfolio=book, market=market,
        limits=[
            RatesLimit(move=BasisPoints(lower=-150, upper=150)),
            RatesLimit(currency="JPY", move=BasisPoints(lower=-50, upper=100)),
            RatesLimit(currency="USD", tenor="10Y", move=BasisPoints(lower=-75, upper=75)),
            FxLimit(pair="USDJPY", move=Percent(lower=-10, upper=10)),
        ],
        dependence=dependence, joint_constraints=(slope,),
    )
    return LinearStressFixture(book=book, prepared=prepared, dependence=dependence,
        slope=slope, short=short, long=long, domain=domain)


def main():
    fixture = build()
    domain, prepared = fixture.domain, fixture.prepared
    print("Effective physical limits")
    for item in domain.effective_limits:
        print(f"{item.key.kind:10} {item.key.qualifier:16} "
              f"{dict(item.attributes).get('tenor', ''):4} "
              f"[{item.lower:+.0f}, {item.upper:+.0f}] {item.coordinate_unit}; "
              f"winning rules {item.winning_rule_indices}")


    def candidate(name, rate_move, fx_move):
        coordinates = domain.coordinates({
            key: fx_move if key.kind == "FX_SPOT" else rate_move
            for key in domain.factor_keys
        })
        return StressCandidate(candidate_id=name, coordinates=coordinates)


    candidates = (
        candidate("unchanged", 0., 0.),
        candidate("rates up, USD stronger", 20., 3.),
        candidate("rates down, USD weaker", -25., -5.),
        candidate("rates down, USD stronger", -25., 5.),
    )
    worst = search_batched_stress_candidates(domain=domain, prepared=prepared, candidates=candidates)
    reverse = search_batched_stress_candidates(
        domain=domain, prepared=prepared, candidates=candidates,
        objective=StressObjective(kind="reverse_min_severity", loss_target=10_000.),
    )

    print(f"\nBase NPV: USD {worst.base.npv:,.2f}")
    for row in worst.evaluations:
        print(f"{row.candidate_id:26} loss USD {row.loss:>12,.2f}; severity {row.severity:.3f}")
    print(f"Worst supplied candidate: {worst.selected.candidate_id}")
    print("Reverse stress:",
        reverse.selected.candidate_id if reverse.target_reached else "target not established")
    print("No continuous or global optimum is claimed.")


if __name__ == "__main__":
    main()
