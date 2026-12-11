# Define a stress test before choosing how to search

A stress test asks which combinations of market moves are admissible and how
much money the portfolio loses under them. A reverse stress asks for the
least severe move reaching a specified loss. Keep these separate:

1. Select the actual pricing factors of the portfolio, with their physical
   source identifiers and base levels.
2. Author economically meaningful limits.
3. Compile those limits and any joint constraints into one immutable domain.
4. Generate candidate moves using a separate search policy.
5. Reprice each candidate exactly, then compare the losses and severity.

INGOT's public `ingot.stress` package implements this domain compiler and
exact **finite candidate-set** selection. It does not claim a continuous
global optimizer, tail probability, or a proxy-certified worst case.

## Express limits as a policy

Use a typed `Portfolio` as `book` and a source-selected `StressMarket`
as `market`. For a portfolio that actually has all of the following active
factors, the policy can look like this:

```python
from ingot.stress import (
    BasisPoints, Percent, RatesLimit, CreditLimit,
    EquityLimit, FxLimit, StressDomain,
)

domain = StressDomain.from_portfolio(
    portfolio=book,
    market=market,
    limits=[
        RatesLimit(move=BasisPoints(lower=-150, upper=150)),
        RatesLimit(currency="JPY", move=BasisPoints(lower=-50, upper=100)),
        RatesLimit(currency="USD", tenor="10Y", move=BasisPoints(lower=-75, upper=75)),
        CreditLimit(move=BasisPoints(lower=0, upper=200)),
        CreditLimit(sector="Financials", rating="BBB", move=BasisPoints(lower=0, upper=350)),
        EquityLimit(region="Europe", move=Percent(lower=-30, upper=10)),
        FxLimit(pair="USDJPY", move=Percent(lower=-10, upper=10)),
    ],
    dependence=historical_dependence,
)
```

The example allows general rate moves of ±150 bp, asymmetric moves of
−50/+100 bp for JPY, and ±75 bp for explicitly labelled USD 10Y factors.
It permits widening credit spreads, with a larger limit for BBB financials.
European equity prices may fall 30% or rise 10%; USD/JPY may move ±10%.

**Scoping is not rule order.** A rule with a proper superset of the matching
selector fields supersedes its more general parent. Two intersecting rules
such as `RatesLimit(currency="JPY", ...)` and
`RatesLimit(tenor="10Y", ...)` are incomparable for JPY 10Y.
If they differ, add a specific JPY+10Y rule or reconcile their moves. Equal
maximal rules with identical moves can coexist; conflicting maximal rules
fail closed. The compiler also rejects unmatched rules and uncovered factors.

Inspect `domain.effective_limits` to see each exact `RiskFactorDefinition`,
its semantic labels, authored lower and upper bounds, base and absolute
physical levels, all matching and winning rule indices (zero-based), and
the resulting coordinate unit. The domain has an immutable source identity.

For an actual smaller book, omit rules for absent families. Use
`VolatilityLimit(kind="OPTIONLET_VOLATILITY", move=BasisPoints(-2, 2))`
for an additive normal-volatility shock, or another explicitly supported
volatility kind. The compiler will reject incompatible units or impossible
physical endpoints rather than truncate them.

### Units are part of the contract

For base physical level \(q\) and authored movement \(x\):

| Move | Physical level | Example |
|---|---|---|
| `BasisPoints` | \(q+10^{-4}x\) | 2% + 50 bp = 2.5% |
| `Percent` | \(q(1+x/100)\) | 150 USD/JPY + 10% = 165 JPY per USD |
| `LogPercent` | \(q\exp(x/100)\) | 150 × exp(0.1) |

Relative/log transforms require a positive base and a positive result; use
additive bp for negative rates. FX/equity spot must remain positive and
volatility and hazard rates nonnegative. A zero movement returns the exact
base physical level. A basis-point move in a decimal volatility coordinate
is an absolute volatility change, not a relative increase or a vega P&L.

A dated zero node is not a calibration quote. The existing factor definition
retains that distinction so a valuation policy cannot silently substitute
node risk for market-quote/rebootstrap risk. A canonical native curve's
calibration quote axes and its own built zero-node axes cannot both be
independently shocked. A generic repricer must provide coherent dependency
handling for any other adapter identities or cross-curve dependencies.
An oriented USD/JPY quote is
not JPY/USD; there is no automatic inverse selector or percentage conversion. Active physical
FX spot edges must form an acyclic undirected currency forest. Reciprocal
pairs, duplicate edges, and redundant triangular crosses reject even if
their base levels happen to be consistent. The exact pricing adapter
derives inverses and crosses from the independently shocked oriented edges.
The generic callback is responsible for that derivation and for coherent
conversion among currencies.

## Bind the actual source axes

The native bridge uses the existing INGOT exact built-node repricer:

```python
from ingot.stress import prepare_batched_stress_market

prepared = prepare_batched_stress_market(
    portfolio=book,
    context=context,
    market_inputs=market_inputs,
    market_configuration=market_configuration,
    spots=spots,
    metadata=metadata,
)
market = prepared.market
```

This genuinely compiles the passed portfolio. The bridge authenticates the
ordered axis, numeric base levels, reporting currency and plan identity.
It currently supports the existing exact fixed/term IRS, deliverable FX
forwards and flat normal cap/floor optionlet subset; no separate pricing
engine or stochastic XVA path is introduced here.

For other exact repricing adapters, declare the dependency closure explicitly:

```python
from ingot.stress import StressMarket, StressFactorMetadata

market = StressMarket.from_registry(
    portfolio=book,
    registry=existing_risk_factor_registry,
    base_values=selected_physical_base_levels,
    trade_factors=declared_trade_factor_dependencies,
    reporting_currency="USD",
    provenance="source market snapshot identifier",
    metadata={
        financial_spread_key: StressFactorMetadata(
            sector="Financials", rating="BBB", issuer=issuer_id,
        ),
        european_equity_key: StressFactorMetadata(region="Europe"),
    },
)
```

This selects the union of exact keys in registry order, with each portfolio
trade explicitly declared. Empty dependencies mean the caller declares
that trade constant. The base vector must cover the exact selected axis;
extra keys, unknown dependencies and duplicate physical aliases fail.
This generic path records the caller's declaration, not independent
authentication of a pricing implementation.

Metadata is supplied explicitly where source identities omit it. In
particular, a date knot needs a source-defined named tenor label for a
tenor selector. Do not infer sector, rating, issuer or region from a curve
name, currency, ticker or counterparty. A relevant selector with unknown
metadata fails closed unless a known label already excludes its scope.

## Optional joint geometry

Use a sample covariance of actual, time-aligned historical market moves
in the same ordered **authored coordinate units**. Supply either a
covariance with provenance, or the original movement matrix:

```python
from ingot.stress import HistoricalDependence, JointStressConstraint

dependence = HistoricalDependence.from_history(
    risk_axis=market.risk_axis,
    coordinate_units=coordinate_units,
    observations=historical_movements,
    radius=4.0,
    provenance=historical_dataset_receipt,
)

slope = JointStressConstraint(
    name="USD 10Y minus 2Y movement",
    coefficients={usd_10y: 1.0, usd_2y: -1.0},
    units={usd_10y: "basis_points", usd_2y: "basis_points"},
    lower=-50.0,
    upper=75.0,
)
```

Pass `dependence=dependence, joint_constraints=(slope,)` to the domain
compiler. Coefficients, factor identities, and units must be explicit.
For a mixed-unit linear constraint, choose coefficients that make economic
sense; INGOT does not invent a unit conversion.

The feasible set is the intersection of the authored box, linear
constraints, and the zero-centered covariance ellipsoid
\(x^T C^+ x\le r^2\), with \(x\in\operatorname{range}(C)\).
Historical sample means are removed only for covariance estimation. There
is no drift of the stress origin. PSD and numerical rank are checked
in dimensionless standardized coordinates; a singular covariance imposes
its nullspace restriction, rather than assigning zero-cost moves to
unobserved directions. No diagonal jitter or invented correlation is added.
The original covariance, rank, eigenvalue threshold and source history
digest are available in the receipt.

The ellipsoid uses a user-chosen severity radius, not a confidence level.
Radius zero contains exactly the unchanged origin.
An explicit feasible anchor proves the intersection is nonempty. The
default zero anchor is sufficient for ordinary stress limits; when
legitimate policy excludes zero, pass an actual feasible coordinate vector
as `feasible_anchor`. Unproven regions reject rather than silently changing
bounds. The unchanged market is still the exact base valuation reference.

## Evaluate and reverse stress

A candidate carries a unique ID and coordinates in the exact domain axis.
Use `domain.coordinates({key: movement, ...})` when building labelled
vectors, and `domain.scenario_values(vector)` to inspect the exact mapped
absolute market levels. All active keys must be supplied. Both ordinary
and reverse stress use the same feasibility checks and valuations.

```python
from ingot.stress import (
    StressCandidate, StressObjective, search_batched_stress_candidates,
)

candidates = (
    StressCandidate(candidate_id="shock-A", coordinates=move_a),
    StressCandidate(candidate_id="shock-B", coordinates=move_b),
)

worst = search_batched_stress_candidates(
    domain=domain,
    prepared=prepared,
    candidates=candidates,
)

reverse = search_batched_stress_candidates(
    domain=domain,
    prepared=prepared,
    candidates=candidates,
    objective=StressObjective(
        kind="reverse_min_severity", loss_target=100_000.0,
    ),
)
```

The selected worst supplied candidate maximizes base NPV minus shocked
NPV, a positive downside in the reporting currency. Reverse stress selects
the least severe supplied candidate whose exact loss meets the target.
With historical dependence, severity is Mahalanobis distance. Without it,
severity is the largest fraction of the corresponding asymmetric box side,
not an assumed probability model. `reverse.target_reached=False` indicates
that the evaluated set did not establish the target, not proof that it is
unreachable.

`StressResult` exposes the input domain/market identities, base valuation,
exact candidate valuations and moves, reporting currency, objective,
`exact_valuation_count`, and selected candidate. The maximum count is
configurable (`max_candidates=10_000`); the unchanged base is valued once
in addition. Each candidate is validated before any pricing. The result
never sets `global_optimum_proven` to true.

A generic external exact repricer may instead use `search_stress_candidates`
with a callback accepting physical levels keyed by `RiskFactorKey` and
returning the existing `ScenarioValuation`. Its evaluation mode explicitly
says caller-declared exact repricing. The native compiled plan requires the
authenticated typed bridge, not a generic bound-method callback.

See the executable [USD swap and JPY FX example](../examples/native_stress_domain.py):

```bash
python examples/native_stress_domain.py
```

The example supplies synthetic dated curves and synthetic movement
observations (not actual market history), compiles seven physical axes and
evaluates four hand-authored scenarios. Credit and equity selectors are
available for explicit registered factors; this does not imply the native
bridge prices every credit or equity product. Continuous optimization and
adaptive/proxy candidate generation are separate future policies and should
always validate proposed candidates against this same domain and reprice
the selected scenarios exactly.
