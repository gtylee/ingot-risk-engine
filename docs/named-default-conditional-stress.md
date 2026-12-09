# Named-counterparty conditional default stress

**Question:** If a named dealer defaults on a chosen date, and markets move as
specified, what is our loss on the remaining trades after enforceable netting
and the collateral that actually settles?

This is a hypothetical **conditional stress loss**, not a pricing CVA, DVA,
a forecast of default probability or a calibrated wrong-way-risk model. A risk
manager can specify one market scenario or several weighted scenarios without
constructing a joint rates/FX/default simulation.

## Run a simple example

From the repository root, with INGOT installed:

```bash
python examples/native_named_default_stress.py
```

The example holds two offsetting EUR/USD deliverable forwards with one dealer
and one explicitly declared legal netting set. Both trades are repriced with
INGOT's existing resolved, two-discount-curve FX pricing kernel, not guessed
loss amounts. The hypothetical EUR/USD spot is either 1.20 or 1.05 USD per
EUR. Assume immediate default and closeout, no CSA, and a 60% loss given
default (LGD). The two scenarios receive equal conditional weight.

| Scenario | Buy EUR forward | Sell EUR forward | Signed net closeout | Loss |
|---|---:|---:|---:|---:|
| EUR-up | $110,000 | -$85,600 | $24,400 | $14,640 |
| EUR-down | -$38,500 | $3,500 | -$35,000 | $0 |

The result is **$7,320 conditional expected loss**. The negative net is not a
loss to us from that dealer's default. We do not take positive exposures on
individual trades before netting. Nor do we offset separate legal netting
sets against one another, even if the counterparty is the same.

## Source contract

Import the typed entry point from `ingot.exposure.conditional_default`.

1. Reprice the portfolio under the stated market shock(s) using an appropriate
   pricing source. Supply a signed, raw, ex-payment remaining-NPV
   `TradeMarkCube`, in the reporting currency, with explicit
   trade/path/calendar-date axes.
2. Bind the market with `ConditionalStressMarket`: a shock identifier,
   source provenance, exact `NumerairePaths`, and optionally an external
   SHA-256 repricing receipt. The result fingerprints the exact supplied
   values and scenario identity. This records lineage, not proof that an
   externally supplied repricer is economically correct.
3. Supply an ordered `CounterpartyMarkAssignment` for every trade, specifying
   its actual counterparty and enforceable legal net. For every set of the
   selected counterparty supply `ConditionalDefaultNettingTerms`, including
   an explicit no-CSA assumption or active cash-VM terms. Sets belonging to
   other counterparties are not included in this named default loss.
4. Specify a default date and closeout date exactly present on the grid, plus
   LGD in [0, 1]. Optional `ConditionalPathWeights` must match the scenario's
   identity and ordered paths and sum to one. These weights describe the
   alternative markets **given the hypothesised default**, not marginal
   default probabilities. If omitted, equal conditional weights are used.
5. Run `run_named_default_stress(request)`. Read the signed raw closeout,
   frozen collateral and payment lineage per net, the path losses and their
   conditional average, in closeout-date reporting currency and once-deflated
   units. The result has no CVA or DVA field.

## If the closeout takes time

A positive margin period of risk (MPOR) must contain explicit paid-cashflow
and carry-factor ledgers, even when there are no payments. The supported
cash-VM mechanics reuse the standard INGOT collateral engine:

* At dates strictly before default, calls use **unshocked** marks supplied on
  the same declared scenario and exact axes. A shock at default must not
  rewrite collateral that was called before default.
* Cash VM due to settle on the default date settles first. Pending transfers
  due later are cancelled; no call is made at or after default. The settled
  balance freezes and accrues to closeout using the stated remuneration.
* Signed payments actually made in (default, closeout] are accumulated once
  to closeout. Payments at default are excluded and payments at closeout are
  included. Raw remaining trade PVs are explicitly ex-payment, so the
  gap ledger is not duplicating cashflows embedded in those marks.
* The closeout is `net V(closeout) + paid gap - frozen VM(closeout)`. The
  loss is LGD times its positive part. Deflation uses the **closeout date**
  numeraire, not the default date value. Separate legal net losses are then
  added before averaging with the conditional scenario weights.

An active CSA requires typed terms, the actual margin schedule, and any
pathwise remuneration fixing ledger on the exact same scenario/currency.
Initial VM is an explicit signed scalar. Supported scope is same-reporting-
currency cash variation margin, scalar thresholds/MTA/settlement lags, stated
remuneration and paid-gap cashflows. No cross-currency collateral, independent
amount, haircuts, security collateral, recovery model, legal agreement
inference, or issuer/default simulation is implied.

The request must explicitly supply a coherent scenario axis. Two independent
simulations with matching shapes but different path identities are rejected.
Future shock-path marks and payments must be established by the caller's
repricing source; this module does not interpolate a missing event date,
infer an omitted gap ledger, or retroactively shock collateral. A full
stochastic credit/market joint law, default masses across dates, bilateral
default ordering and calibrated wrong-way CVA are distinct work and not
claimed here.
