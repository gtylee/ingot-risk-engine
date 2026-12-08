# Original MinimalSetup EUR zero curves

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`build_minimal_setup_eur_closure` reads unchanged pinned MinimalSetup
`ore.xml`, `todaysmarket.xml`, `curveconfig.xml`, `conventions.xml`, and
`market_20160205_flat.txt`. The selected `libor` market configuration falls
back to `default`, where EUR discounting and EONIA use `EUR1D` and Euribor 6M
uses `EUR6M`. Both curves have one tenor-based 1Y zero quote: 2.0% and 2.1%,
respectively, under the declared simple ACT/360, TARGET, two-business-day
spot convention.

ORE's direct-zero source converts the quote to a dated discount factor
`1 / (1 + rate * Actual360(asof, maturity))`. It inserts the as-of node at
one and uses log-linear discount interpolation. The resulting source pillars
are 2017-02-09, with EUR1D discount `0.9798584648884049` and EUR6M discount
`0.9788726649808305`. The two independently repriced zero-rate residuals are
below `1e-15`. The closure records the exact SHA-256 hashes of its five raw
inputs and a dependency graph digest.

`minimal_setup_model_views` preserves the ACT/360 source knots while exposing
an ACT/365F model clock. A caller must supply `through_date`; beyond the one
quoted pillar, both curves use the source's log-linear extrapolation only up
to that explicit date. The focused tests compare dated and off-knot discounts
against an independent QuantLib curve through 2040-02-05 to `1e-12`.

`build_minimal_setup_actual_eur_basket` evaluates the configured eleven EUR
swaption calibration targets on these actual curves and the observed one-quote
constant lognormal surface. Independent QuantLib `SwaptionHelper` market
values agree within `1e-12`. These are source-compatible target prices;
they do not establish native ORE LGM calibration or XVA parity.
