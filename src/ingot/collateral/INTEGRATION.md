# ORE CSA/MPOR integration boundary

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
The original gate needs an explicit coordinate decision and bridge, with t0
and numeraire identity preserved, before a like-for-like comparison can be
claimed.

Pinned `CollatExposureHelper::collateralBalancePaths()` initializes each
scenario account at the t0 margin requirement. It does not start from an
unadjusted zero account when no balance file is supplied. The adapter must
compute that initial transfer from the t0 netting-set value, thresholds,
existing balance, outstanding transfers and direction-specific MTA, then pass
the resulting settled amount as `initial_vm`.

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
collateral adapter must reproduce that source rule on a daily call schedule;
the exact-grid kernel itself must continue to reject missing dates rather than
inventing interpolation.

`CollateralAccount::updateAccountBalance()` compounds the annualized index
rate daily as `(1 + (index_rate - spread) / 365) ** calendar_days`. The kernel
now matches the zero-spread, flat-rate factor. A source adapter still needs
pathwise EONIA rates on each interval and separate receive/pay spreads. Its
input must retain the rate date, path order, currency, and rate source identity.
It must not substitute one effective annual yield for the sampled index
fixings.

The consumer leaves `MporCashFlowMode` unspecified. Pinned `PostProcess`
resolves that to `BothPay` for ActualDate mode. ORE therefore treats cashflows
inside MPOR as paid out and does not add them to exposure. The producer stores
flows, but the consumer's resolved mode controls their exposure treatment. The
adapter must bind that setting and avoid adding those flows a second time.

There is a second convention boundary: pinned `CollatExposureHelper` delays
margin settlement by the MPR for `Symmetric`, while
`NettedExposureCalculator` uses the default-date NPV for that calculation.
This kernel instead forms raw closeout-date value plus supplied gap cashflows
less frozen collateral. That closeout result is a distinct mathematical
contract; do not label it as the source `exposure_nettingset_*` result without
implementing and checking the source calculation path.

The account is closed after `min(netting-set maturity, last cube date) + MPR`;
the source helper then closes it one calendar day later. Carrying collateral
past that cutoff changes the requested exposure profile.

## Deferred report and allocation work

This kernel returns raw closeout exposure per netting set. The integration
layer must use the same source event date for default probability, the exact
closeout date's numeraire for one-time deflation, and the source `BothPay`
cashflow mode. It then computes EPE/ENE/PFE and CVA in the requested report
layer. Pinned ORE selects PFE index `floor(q * (samples - 1) + 0.5)` after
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

The current scalar `CsaTerms` represents equal pay/receive MTA and one
same-currency rate with zero spread. The original example happens to have
equal MTAs in both directions and zero spreads, but daily pathwise EONIA,
direction-specific spreads, daily source call-date generation, MPR payment
dates, source cube interpolation, account closure, consumer cashflow mode,
XVA/report generation and marginal allocation remain integration work.
Initial margin, independent amounts, haircuts and cross-currency collateral
also remain outside this kernel.
