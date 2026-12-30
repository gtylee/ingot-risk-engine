# ORE CSA/MPOR integration boundary

> **Historical integration boundary.** This note retains the original source
> request and kernel contract. Later bounded source adapters implement the
> selected native Symmetric MPOR workflow and active-CSA cases; see
> [current MPOR evidence](../../../docs/ore-mpor-cli.md) and
> [active collateral evidence](../../../docs/active-mixed-csa-stress.md).
> The pure kernel described here does not itself become a source dispatcher.

This package is a pure same-currency cash variation-margin and closeout kernel.
It accepts exact caller-supplied event dates, raw netting-set marks, and
explicitly accumulated gap cashflows. It does not build a market, interpolate
the ORE simulation cube, schedule calls from XML, select an active CSA, or
write exposure reports.

## Original ExposureWithCollateral request

The gate is `Examples/ExposureWithCollateral/Input/ore_mpor.xml` at ORE
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. It consumes the cube and scenario
data produced by `Examples/ExposureWithCollateral/Input/ore.xml` under
`Output/nocollateral`; its own simulation analytic is inactive. The producer
uses `storeFlows=Y`, grid `290,2W`, 1,000 paths and seed 42. The request uses
base currency EUR, `Symmetric` calculation, 95% PFE, CVA only, and marginal
trade allocation with limit 1.0.

`netting_mpor.xml` defines two independent EUR netting sets. Both are bilateral,
have zero pay/receive thresholds, call and post every calendar day, use a
two-week margin period of risk, EUR-EONIA collateral remuneration, zero
collateral spreads, and zero independent amount. CPTY_A has zero pay/receive
MTA; CPTY_B has €5 million in each direction. No collateral-balance file is
enabled by this request.

## Source-bound XML request adapter

`ingot.adapters.ore_collateral_request.resolve_ore_symmetric_mpor_request(
consumer_ore_xml, producer_ore_xml)` parses the consumer `ore_mpor.xml`, producer `ore.xml`, its
`netting_mpor.xml`, `simulation.xml`, and `portfolio.xml`. Exact copies of the
input XML at PythonORE commit `e2dff507ce68d30a8f23aa067f4a7112270bf635` are
kept under `tests/unit/collateral/fixtures/exposure_with_collateral/`; the
fixture provenance file lists their pinned ORE paths. The adapter stores SHA256
hashes for those configuration files.

The parsed request resolves both active bilateral EUR CSAs without merging
their terms. It preserves pay/receive thresholds, directional MTAs, EUR-EONIA
index, call/post frequencies, 2W MPOR, independent amount, collateral spreads,
and eligible currencies. Call and post dates are generated as unadjusted
calendar-day periods after t0 through a caller-supplied horizon; they do not
apply business-day adjustment or materialize daily marks. For the original
request this produces daily event dates. `NettingSetTerms.closeout_horizon`
returns a separate typed `MporCloseoutHorizon` of 14 calendar days, so closeout
is anchored at `default + MPOR`; pending VM settlement is anchored at
`call + CsaTerms.settlement_lag_days`. The XML does not specify a transfer
settlement lag, so `to_kernel_terms()` requires that convention explicitly and
never maps `MarginPeriodOfRisk` to it. A synthetic regression uses a 7-day
transfer lag and a 14-day closeout horizon.
`to_kernel_terms()` retains the scalar-rate API and requires an explicit flat
fallback rate. A separate typed `PathwiseFixingLedger` supplies a configured
index and pathwise rates when scenario-index observations are available.

The request resolves `calculationType=Symmetric`; absent `MporMode` is recorded
as the source default `ActualDate`, and absent `MporCashFlowMode` resolves to
the source `BothPay` default. Explicit `BothPay` is accepted; another mode
fails closed. Requested marginal allocation and its 1.0 threshold are retained.
The original XML has no active `collateralBalancesFile`, so
`initial_collateral()` uses a supplied raw t0 netting mark, signed threshold,
and the direction-specific MTA to compute the settled t0 transfer. The parser
does not have that t0 mark and never invents an amount.

Source lineage binds the consumer's `../nocollateral/cube.csv.gz` and
`scenariodata.csv.gz` references to the producer's `Output/nocollateral`
artifacts, and records source asof, currency, portfolio/configuration hashes,
grid (`290,2W`), sequence, seed and sample count. Its named readiness checks
remain unavailable until upstream evidence verifies cube and scenario bytes,
run identity/path order, daily expanded marks, t0 netting marks, the netting-set
horizon, and per-trade default NPVs required by marginal allocation. The
source-bounded predecessor adapter can build a pathwise index-fixing diagnostic
from INGOT LGM paths, but that does not verify the configured ORE output
artifacts. `require_source_prerequisites()` reports those exact missing items.
This parser reads input XML only; it does not read generated or historical
cubes and does not launch ORE.

INGOT's existing MinimalSetup netting reader is limited to one inactive CSA
with zero MPOR, so it does not cover this active two-netting-set contract.

## Source mechanics the adapter must provide

The value coordinates also differ. Pinned
`OREAnalytics/orea/engine/valuationcalculator.cpp::NPVCalculator::npv()` stores
`NPV * FX / numeraire` in the cube, and
`OREAnalytics/orea/cube/cubeinterpretation.cpp::getDefaultNpv()` returns that
stored value unchanged. ORE therefore builds its future
collateral shortfall and exposure in numeraire-deflated units (the t0
numeraire is one). This kernel accepts raw `TradeMarkCube` marks, subtracts
collateral in raw currency, and leaves closeout deflation to a separate typed
handoff. It is not a drop-in reproduction of the native cube calculation.
The symmetric-MPOR bridge below now provides an explicit raw-to-deflated
default-date handoff for synthetic, same-currency marks. A source adapter still
has to bind native cube coordinates, the t0 balance and exact event grid before
a like-for-like comparison can be claimed.

## Typed symmetric-MPOR default-date bridge

`symmetric_mpor_from_raw_marks()` accepts only raw `TradeMarkCube` inputs. It
checks scenario, currency, measure, clock and ordered paths; sums trades within
the requested netting set; runs the raw-unit VM ledger; and returns
`RawSymmetricMporPaths`. Each event uses the mark on its **default date**:
`raw_exposure(t) = netting_set_mark(t) - settled_collateral(t)`. It does not
substitute the later closeout mark. The supplied closeout date must be exactly
the separate typed `MporCloseoutHorizon` after default and exist on the exact
mark grid. Pending transfers use the call-date settlement lag in `CsaTerms`;
that clock does not define the default-to-closeout horizon.

The raw result keeps settled collateral and outstanding pending VM in separate
currency-unit fields. A call made on default date remains pending until its
contractual settlement date and is not treated as received collateral at
default. The output fixes `cashflow_mode="BothPay"`; typed gap-cashflow inputs,
when supplied, retain their amounts and payment provenance as **excluded**.
They do not change the symmetric default-date exposure. Passing another
cashflow mode fails closed.

`deflate_symmetric_mpor_paths()` consumes only `RawSymmetricMporPaths` and
`NumerairePaths`; it divides the default-date exposure, frozen settled balance
and pending balance by the exact `N(default_date)` once. The resulting
`DeflatedSymmetricMporPaths` records those divisors and retains the source raw
paths. `NumerairePaths` requires `N(0)=1`, and the bridge rejects a missing
default date rather than interpolating. It rejects an already-deflated mark
cube at the collateralization boundary and rejects a second deflation. The
general `CollateralizedCloseoutPaths` contract remains separate: it uses
closeout-date marks, can add accumulated gap cashflows and deflates at closeout.

This matches the selected coordinate formula for ORE-style symmetric default
NPV, `(V(t) - C_settled(t)) / N(t)`, while keeping raw CSA state distinct from
the deflated exposure. The pinned PythonORE source at commit
`e2dff507ce68d30a8f23aa067f4a7112270bf635` documents `NPV/N` in
`src/pythonore/compute/irs_xva_utils.py::deflate_lgm_npv_paths()` and applies no
extra discount weight for `exposure_discounting="numeraire_deflated"` in
`compute_xva_from_exposure_profile()`. Its
`src/pythonore/runtime/exposure_profiles.py::build_ore_exposure_profile_from_paths()`
also anchors t0 exposure to valuation paths rather than a later closeout mark.
These are source conventions and math checks only, not evidence that the native
cube/collateral adapter is at parity.

The callable bridge currently requires raw marks for collateral calls. It does
not recover raw marks from `DiscountedMarkCube`, infer an account opening
balance, create daily calls, interpolate the source 2W cube, produce pathwise
EONIA accrual, or integrate the returned event paths into CVA/DVA reports.

Pinned `CollatExposureHelper::collateralBalancePaths()` initializes each
scenario account at the t0 margin requirement. It does not start from an
unadjusted zero account when no balance file is supplied. The adapter must
compute that initial transfer from the t0 netting-set value, thresholds,
existing balance, outstanding transfers and direction-specific MTA, then pass
the resulting settled amount as `initial_vm`.

The paired ActualDate/NoLag producer and saved-cube XVA consume signed opening
cash VM via `OpeningVariationMargin` in the stored-cube adapter. Each XML
balance must identify a unique active netting set, have explicit zero IM,
and use both the CSA currency and the reporting currency. The as-of exposure
subtracts the actual opening VM, while as-of ExpectedCollateral records
the full netting NPV as in native ORE. The projected account uses the same
first delivery calculation as the typed Python entry. A net with no explicit
balance starts with the existing zero-balance policy.

ORE advances call and post dates separately from t0 by their configured
calendar periods. For this request both are 1D. A symmetric margin call pays
at request date plus the two-week MPR. On each call ORE updates account balance,
settles transfers due that day, includes all remaining pending transfers when
computing shortfall, applies the relevant directional MTA, then adds the new
call. At default, the balance settled by that date is frozen; later pending
calls do not enter the balance.

The source simulation grid is every two weeks, while calls are daily. Pinned
`CollatExposureHelper.cpp` uses flat-forward interpolation for values between
scenario dates: it selects the next scenario point, uses the first scenario
point before the first point, and holds the last value after the final point.
It applies this to netting values and the supplied collateral-index data. The
typed fixing ledger and collateral kernel implement the next-update rule for
pathwise rates; the exact raw-mark grid continues to reject missing dates.

`CollateralAccount::updateAccountBalance()` compounds the annualized index
rate daily as `(1 + (index_rate - spread) / 365) ** calendar_days`. The kernel
supports typed pathwise index fixings and compounds each calendar day; scalar
callers retain the flat-rate API. Receive/pay spreads are subtracted according
to the settled-balance sign. The pathwise input retains index, update/fixing
dates, path order, currency, scenario identity, and source fingerprint. The
selected original CSA has zero spreads.

The consumer leaves `MporCashFlowMode` unspecified. Pinned `PostProcess`
resolves that to `BothPay` for ActualDate mode. ORE therefore treats cashflows
inside MPOR as paid out and does not add them to exposure. The producer stores
flows, but the consumer's resolved mode controls their exposure treatment. The
adapter must bind that setting and avoid adding those flows a second time.

There is a second convention boundary: pinned `CollatExposureHelper` delays
margin settlement by the MPR for `Symmetric`, while
`NettedExposureCalculator` uses the default-date NPV for that calculation.
The generic closeout kernel instead forms raw closeout-date value plus supplied
gap cashflows less frozen collateral. That closeout result is a distinct
mathematical contract; do not label it as the source
`exposure_nettingset_*` result without implementing and checking the source
calculation path.

The account is closed after `min(netting-set maturity, last cube date) + MPR`;
the source helper then closes it one calendar day later. Carrying collateral
past that cutoff changes the requested exposure profile.

## Closeout MPOR signed-flow policy

`accumulate_gap_cashflows()` accepts ORE's explicit `NonePay`, `WePay`,
`TheyPay`, and `BothPay` modes. `NonePay` includes both signed sides of each
payment in `(default, closeout]`; `WePay` keeps positive rows and `TheyPay`
keeps negative rows; `BothPay` contributes zero. Factors and the source ledger
remain bound and payments are included at most once.

`StickyDate` is separate: classic NoLag XVA requires `MporCashFlowMode=NonePay`,
but its closeout valuation already carries the intervening flows. The adapter
therefore requires `ExposureProductCloseoutInputs.mark_mpor_mode` to bind
`StickyDate`, records the mode while returning a zero separate gap, and rejects
other payment modes. This prevents paid-flow ledgers from being added on top
of an unverified or sticky-date closeout mark. The generic closeout kernel
still returns raw closeout exposure and does not itself implement the native
XVA report path.

## Deferred report and allocation work

The generic closeout kernel returns raw closeout exposure per netting set. Its
integration layer uses the closeout date's numeraire once. The symmetric-MPOR
bridge instead carries its own default-date deflated type and `BothPay` mode.
Report integration must keep these contracts distinct before computing
EPE/ENE/PFE and CVA. Pinned ORE selects PFE index
`floor(q * (samples - 1) + 0.5)` after
sorting path exposures and clips negative PFE to zero.

`allocationMethod=Marginal` is not implemented by this collateral kernel.
Pinned `NettedExposureCalculator` allocates each path/date's net exposure to
trades as follows: when collateral balance is zero, use that trade's default
NPV; when `abs(netting-set default NPV) <= marginalAllocationLimit`, divide
net exposure by the netting-set trade count; otherwise multiply net exposure
by the trade default NPV divided by the netting-set default NPV. It accumulates
positive and negative allocations separately and averages over paths. For
this XML the limit is 1.0. The report adapter must preserve these signed
branches and demonstrate that allocations sum to netting-set EPE/ENE within
the native report precision.

## Kernel exclusions

`CsaTerms` represents equal pay/receive MTA and either the legacy scalar rate
or a separately supplied pathwise fixing ledger. The original example has
equal MTAs and zero spreads. The source-bounded predecessor diagnostic now
binds `BothPay` and daily EONIA remuneration. Source cube/report parity,
XVA/report generation and marginal allocation remain integration work.
Initial margin, independent amounts, haircuts and cross-currency collateral
also remain outside this kernel.
