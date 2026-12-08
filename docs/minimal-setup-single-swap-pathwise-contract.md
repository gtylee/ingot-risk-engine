# MinimalSetup single-swap pathwise integration contract

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

This is an integration boundary for a future **actual raw-input** single EUR
fixed/EURIBOR-6M swap run. It does not mark the original `ore.xml` analytics as
supported. The assembled portfolio/model candidates are awaiting independent
review; no unreviewed market or model parameters enter this contract.

## Required typed inputs

An eventual entrypoint should take the unchanged `ore.xml` input directory and
one explicitly selected trade ID, a reviewed typed `MinimalSetupActualCurveBasket`
with source and model-clock EUR discount/projection views, a reviewed fitted
EUR and GBP LGM model with exact calibration digests, and a reviewed FX model
target/fit. It must take an explicit `run_id`, random-stream specification,
observation/default/closeout/margin dates, and a netting-set-to-legal-obligor
mapping. The existing `MinimalSetupCreditFundingClosure` supplies typed BANK
and CPTY_A/CPTY_B credit, recovery, and separate lending/borrowing roles; the
`MinimalFxVolClosure` currently supplies **ATM targets only**, not fitted FX
model parameters.

The path generator should use `DomesticGaussianPaths` under the EUR domestic
bank-account measure, with EUR and GBP LGM states, account paths and GBP/EUR
spot, on the exact union of contractual fixing/accrual/payment dates and
observation/default/closeout/margin events. The shared curve clock is ACT/365F;
source curve day counters and quote clocks remain separate. `ScenarioIdentity`
must bind run ID, path ordering, base/measure currency, measure, clock and
reference date. Model and curve fingerprints must match the exact paths that
are valued. No global QuantLib date change is allowed during path valuation.

## Valuation and risk boundary

The EUR swap pricer should consume contractual `CashflowSpec` rows, immutable
projection and discount views, observed historical fixings, and the reviewed
EUR model. Before fixing, the conditional named-index coupon must use the
payment-bond Gaussian adjustment already implemented in
`scenario_pricing/swap.py`; at fixing it must lock the raw index rate once,
add contractual spread once, and put signed cashflow in a paid ledger at
payment. Marks are ex-dividend. The GBP state and FX path are required by the
actual cross-asset model even though this one EUR swap pays only EUR.

Raw marks can then enter `TradeMarkCube` with an explicit [date,path] to
[trade,path,date] adapter. A EUR bank-account deflator is applied **once**.
`NettingAssignments`, closeout and gap-cashflow types, and
`BoundNettingCredit` must use the same scenario identity and exact legal
obligor. The credit endpoints are survival increments on their own dated
curve; lending/borrowing curves enter `calculate_funding` with the existing
sign convention. Inactive CSA and zero MPOR should be explicit cases, with
nonzero MPOR including paid cashflows inside the gap. An output may report
only computed NPV, CVA, DVA, FCA and FBA columns, with source/model digests.

## Acceptance before a full run

1. Reviewed portfolio, schedule, LGM/FX fit and source digests are exact;
   missing roles fail closed. Source quotes and calibration residuals are
   reported separately from scenario statistical residuals.
2. Zero-volatility t0 mark and every signed dated cashflow reconcile with
   the source-built deterministic price. Exact fixing and payment dates have
   locked rates, ex-dividend marks and a paid ledger.
3. For seeded nonzero volatility, bond/numeraire and cum-dividend gains are
   checked at every observation against a predeclared five-standard-error
   gate using independent path families. Path identity and model/curve source
   substitutions are rejected.
4. Zero hazard and full recovery give zero credit adjustment. A separate
   endpoint sum reproduces CVA/DVA on the same arrays. Zero spread gives zero
   FVA; FCA/FBA signs and a nonzero MPOR interior payment are checked.

Native ORE pathwise comparison requires matching its Sobol Brownian bridge
stream, process grid, cross-asset calibration and report conventions. Until
those are reviewed and connected, this contract authorizes only a clearly
labelled INGOT supplied-path diagnostic, not original Example analytics parity.
