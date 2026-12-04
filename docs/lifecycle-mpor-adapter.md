# Synthetic lifecycle to MPOR bridge

`paid_ledgers_from_lifecycle` consumes one `LifecycleState` per ordered scenario
path. It uses the lifecycle's existing `CashflowId`, `FixingKey` state, and
`ScenarioIdentity`. It separates payments settled on or before the scenario
as-of date from future paid dividends. Only the future ledger feeds gap
cashflows. The caller must replay every path through `required_through`, the
latest required closeout date.
The caller must supply the resolved plan's SHA-256 digest. Every path state
must carry that same expected digest before any payment aggregation; the
returned ledger pair preserves it as provenance. Equal cashflow IDs and dates
alone do not establish that paths used the same economic plan.

Each payment ID is a lossless JSON encoding of its `CashflowId` fields. The
adapter requires matching payment IDs and dates across paths, a single netting
set and currency, and exact path order. An empty future ledger is valid.

`BoundNettingCredit` names the counterparty and own obligors for one netting
set and binds caller-supplied `CreditInputs` and its provenance to the same
scenario identity and currency. Credit curves use their declared day count,
which may differ from the scenario model clock. Survival dates must be exactly the
reference date followed by default dates, and both curves must start at one.
The bridge forms separate survival
decrements at default `t`, then uses the existing closeout integrator, which
deflates raw exposure once at `N(tau)`. Recoveries and the independent-credit
unilateral CVA/DVA assumption come from those explicit inputs.

This is a synthetic, same-currency workflow. It does not infer survival curves,
cashflow accumulation factors, numeraire ratios, or closeout dates. Opening
settled history is excluded from `(t, tau]` gap dividends.
