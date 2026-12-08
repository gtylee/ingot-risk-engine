# Historical native API convergence task

This checklist accompanies the native deterministic pricing candidate.
Implement it after integrating the active product, MPOR, risk, and exercise
workers into a reviewable main tree.

## Landed in this candidate

- Public typed request and in-memory result contracts.
- In-memory dated discount curve inputs with explicit currency and identity.
- Explicit discount and named-index projection bindings.
- Fixed and registered term-IBOR swap pricing through the existing isolated
  QuantLib cashflow evaluator.
- USD and GBP unit coverage, ORE-input route equivalence, and A-B-A context
  isolation regression.
- A user-runnable example and fail-closed selection for unfinished analytics.

## First convergence pass

1. Rebase this candidate on the integrated main commit and inspect changes to
   domain/trades.py, market/native_inputs.py, cashflows, scenario_pricing,
   simulation, collateral, and sensitivity. Preserve each existing module
   owner; resolve competing contracts before changing a shared file.
2. Run the native API and affected domain tests. Keep the ORE fixture comparison
   as an INGOT typed-route regression. Do not describe it as fresh native ORE
   executable parity.
3. Add source-independent curve recipes only where the convention and helper
   instruments are present as typed request data. Reuse existing market
   builders; do not call the ORE XML selectors from api.py.
4. Add product pricing by calling the completed product and scenario-pricing
   kernels. api.py should remain an orchestration layer and should not grow
   payoff formulas.

## Work that waits for worker contracts

- **FX, FRA and cap/floor:** wait for their final trade/product, deterministic
  result and scenario valuation contracts. Then register each supported
  product/analytic/model combination with explicit market roles.
- **CCS:** wait for the final contract-book, reset FX, principal event and paid
  cashflow identity contracts. Add multi-currency simulation pricing only
  after both domestic and foreign curve selections are explicit.
- **MPOR and collateral:** wait for the consolidated dated margin events,
  closeout schedule and gap ledger interfaces. Native XVA must net the whole
  portfolio before positive-part exposure and must deflate exactly once.
- **Exercise:** wait for exercise, notice, settlement, fee and lifecycle
  semantics to be represented by the settled product contract.
- **Risk:** wait for the semantic factor binding and portfolio repricing
  contracts. Keep ORE factor labels at the adapter/report edge.

Credit and funding kernels can already integrate typed marks, credit curves and
discount weights. A complete independent native XVA workflow still depends on
the settled portfolio mark cube, netting, paid-flow, collateral, closeout and
model-identity contracts. Do not add a parallel cube or cashflow ledger while
those worker contracts are being integrated.

## ORE convergence after native lane acceptance

1. Add an ORE adapter that translates a resolved RunRequest and selected
   MarketSnapshot into the native typed request for the supported lane.
2. Compare typed trade values and cashflows using the focused parity test and
   preserve existing ORE report schema through the report adapter.
3. Move the ordinary ORE swap route onto shared orchestration only after
   numerical parity, alternate configured curve IDs, missing fixing rejection,
   and source role mutation tests pass.
4. Keep remaining source-bounded ORE capabilities routed to their adapters
   until a matching native lane is complete. Do not add internal compatibility
   facades while moving callers.

## Acceptance when the other contracts settle

- One request prices the portfolio once per compatible market/scenario state.
- Native callers need no XML, CSV output, fixture path, or QuantLib handle.
- XML and native requests with equivalent economic terms match at the typed
  result boundary.
- Alternate currency and renamed discount/projection curve IDs remain valid.
- Unsupported product/analytic combinations and missing selected inputs fail
  before reports or partial result publication.
- Cross-factor repricing, netting, seeded paths, and A-B-A isolation retain
  their declared identities.
