# Native multicurrency cash collateral, MPOR and funding

The native ten-currency swap/FX workflow can apply bilateral cash variation
margin, settlement delays and ORE-style symmetric MPOR on a single exact-event
Monte Carlo simulation. A separate named funding curve for borrowing and lending
adds FCA/FBA. These are **reporting-currency cash CSAs**, not arbitrary
collateral-currency/asset selection. Nothing is inferred from currency names.

## Explicit native request

The existing multicurrency request still owns contracts, market inputs, model,
path count, seed, default assessment dates and static bilateral credit. Add one
CSA per legal netting set to collateralise; omitted agreements stay unsecured.
For example, if `request` is the ten-currency request and its reporting currency
is CAD:

```python
from datetime import timedelta
from ingot.collateral.margin_types import CsaTerms
from ingot.collateral.symmetric_types import MporCloseoutHorizon
from ingot.native_collateral import (
    NativeCsa, NativeCollateralConfiguration, run_cross_currency_collateral_xva,
)

asof = request.context.asof
assessment_dates = request.scenario.observation_dates
terms = NativeCollateralConfiguration(
    csas=(
        NativeCsa(
            netting_set="netA",
            terms=CsaTerms(
                currency=request.context.base_currency,
                threshold_received=10_000,
                threshold_posted=25_000,
                minimum_transfer_amount=5_000,
                settlement_lag_days=14,
                remuneration_rate=0.025,
            ),
            call_dates=tuple(
                d for d in assessment_dates[1:]
            ),
            mpor=MporCloseoutHorizon(source_period="2W", calendar_days=14),
        ),
    ),
    borrowing_curve_id="borrow",  # DatedCurve IDs in the same request market
    lending_curve_id="lend",
)
paths, raw_exposure, unsecured, result = run_cross_currency_collateral_xva(
    request=request, config=terms,
)
print(unsecured.cva, result.xva.cva, result.xva.dva, result.fva)
print(result.raw_profiles["netA"].pfe)
print(result.collateral["netA"].raw_paths.pending_vm)
```

Omit both funding IDs for credit-only results. The configured physical dated
curves are resolved from the request's market in the reporting currency, with
the discount curve checked against the actual scenario's source fingerprint.
The result retains a SHA256 receipt for raw marks, path values, dates, legal
assignments, CSA configuration, credit and funding sources.

For a pre-existing shared mixed-product path workflow, first augment its
requested observation grid with
`collateral_observation_grid(default_dates, config)`, then hand its exact
native exposure to `collateral_xva_from_native_paths`. This keeps pricing
and collateral separate. The latter validates path/grid/assignment identity.

## Mechanics and boundaries

1. Net signed marks by legal agreement, not by currency or counterparty alone.
2. The unilateral cash threshold in each direction determines the target
   balance. Opening balance is explicitly supplied or starts at the
   threshold/MTA-adjusted t0 requirement.
3. A call considers both current settled VM and all pending transfers. The
   direction-symmetric MTA suppresses small calls. Only due transfers settle,
   on actual event dates. Existing collateral accrues the stated scalar rate
   with separate received/posted spreads and daily compounding.
4. Under **Symmetric/BothPay** MPOR, the default-date market mark is reduced by
   settled collateral, not by unsettled calls. The separately stated MPOR
   closeout date is validated on the exact grid. It does not replace the
   default-date mark with a future mark or add paid coupon cashflows.
   Setting settlement lag equal to MPOR reflects ORE's selected symmetric lag
   convention; the native configuration retains distinct fields.
5. PFE is the raw nonnegative residual mark nearest order statistic. Credit
   uses the residual deflated once at default. CVA/DVA integrate right-endpoint
   EPE/ENE against counterparty/own survival decrements respectively. FCA/FBA
   integrate the same once-deflated profiles using borrowing/OIS and lending/OIS
   discount-factor ratios, with joint survival on the left endpoint.
6. The uncollateralized comparison is computed on the **same paths and
   assessment dates**. Collateral reduces one kind of exposure but creates
   risk on collateral already posted: CVA is not guaranteed to fall for a
   negative book. The cash ledger follows the caller's schedule; final release
   of residual VM, including amounts below MTA, is not automatically inferred
   from a netting set's maturity.

This route is distinct from future-mark gap-closeout, sticky MPOR, dynamic
credit, pathwise CSA remuneration indices, foreign collateral conversion,
directional MTA, IM, and collateralised trade allocation. The raw native output
is an exact-event synthetic economic check, not a claim of complete ORE XML
or production matching.

## Evidence: ten currencies, 26 trades, 2,048 paths

The acceptance fixture in
`tests/unit/collateral/test_native_collateral_xva.py` exercises the CAD
reporting market and nine FX factors, with ten fixed/fixed cashflow probes,
five floating IRSs, nine domestic FX forwards and two foreign/foreign
FX forwards. Two distinct legal CSAs use nonzero asymmetric thresholds,
symmetric MTA, 7/14-day delayed transfers, different remuneration and nonzero
spreads. Calls occur on ordinary and separately inserted dates, including
one assessed date with actual nonzero pending transfers in both CSAs.

A local 2,048-path run has 108 exact dates (including 5 assessment dates),
5.75 million raw marks, and took about 4.1s including simulation, pricing,
collateral/XVA and named funding on a Mac Studio. This is not an ORE speed
comparison. An independent vectorised ledger reconstructs every state,
and explicit NumPy formulas independently reconcile settled and pending
balances, residual/deflated paths, PFE, CVA/DVA and FCA/FBA at 128 and 2,048
paths. The named OIS mismatch test rejects a modified market source.

| Measure (CAD) | Value |
|---|---:|
| Unsecured CVA / DVA (same assessment dates) | 976.54 / 5,817.15 |
| Settled-collateral CVA / DVA | 7,510.52 / 2,935.00 |
| Joint-survival FVA | 2,652.51 |
| netA peak absolute settled / pending cash | 1,762,561.10 / 376,148.41 |
| netB peak absolute settled / pending cash | 1,198,002.55 / 217,797.85 |

The increase in CVA here is deliberate evidence, not an optimisation
claim; the underlying book has predominantly negative marks, and margin
already posted can outweigh a subsequent negative mark.

Two independent fresh ORE comparisons were also rerun from the pinned
native source. The established five-currency active mixed collateral lane
(16 trades, 128 paths, 4 active CSAs across EUR/USD/GBP) reconciles 165,904
raw marks within native precision and 410 profile dates within one cent;
all five netting CVAs match reported cents. A separate named DVA/FVA
source case matches all native report fields. These prove the existing
source-compatible collateral and funding conventions in their own
scopes, not that the new ten-currency synthetic path set reproduces ORE
path by path or that native ORE combined active+funding has been compared.

```sh
python -m pytest -q tests/unit/collateral/test_native_collateral_xva.py
INGOT_NATIVE_ORACLE=1 \
  INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine \
  INGOT_ORE_EXECUTABLE=/path/to/ore \
  python -m pytest -q -s \
  'tests/integration/novel_multicurrency/test_active_mixed_stress.py::test_native_active_mixed_netting_economics[linear16-128]' \
  tests/integration/novel_multicurrency/test_linear_xva_controls.py::test_named_dva_and_fva_requested_fields_are_genuinely_computed
```

## Combined source-calibrated product gate

The shared calibrated-market fixture builds the 20 OIS/projection curves
and nine spot orientations from the ten-currency raw market input, with
independent ORE curve/payment/spot verification in
`tests/integration/test_native_ten_currency_curves.py`. The LGM model
parameters, additional OIS/resettable CCS contracts, credit curves, funding
spreads and CSA terms are illustrative rather than historically calibrated.
No native path or report output enters the native mixed-product run.

In one common scenario market, the extended book comprises **41 trades**
including all ten local term indices, all ten local overnight indices,
deliverable FX forwards and two resettable foreign/foreign CCS. The two
source legal netting sets have different cash thresholds/spreads and
7- or 14-day lagged VM/MPOR. Funding curves are explicitly built with
+80bp borrowing and -40bp lending relative to the calibrated CAD OIS.

The 2,048-path acceptance run inserted 412 exact events for paying/fixing,
margin calls, settlement and closeout, generating 34,594,816 raw marks.
Simulation, pricing and collateral/funding took 21.17s locally. The separate
vectorised ledger reconstructs each margin date on every path; it reconciles
raw/deflated assessed exposures and independently integrates all credit and
funding terms using QuantLib dated discount ratios. Both legal CSAs exhibit
genuine settled and pending cash.

| Measure (CAD, 2,048 paths) | Value |
|---|---:|
| Unsecured CVA / DVA | 5,489.71 / 4,245.36 |
| Active cash-CSA CVA / DVA | 3,238.35 / 205.11 |
| FCA / FBA / FVA | 2,236.49 / -136.00 / 2,100.48 |
| CPTY_A max absolute settled / pending | 844,858.60 / 241,140.27 |
| CPTY_B max absolute settled / pending | 1,131,027.75 / 288,406.86 |

The same test also passed at 128 paths. Reproduce the larger scale without
enabling the separate native ORE executable tests:

```sh
INGOT_TEN_CCY_COLLATERAL_PATHS=2048 python -m pytest -q -s \
    tests/unit/collateral/test_native_calibrated_collateral_composition.py
```

This strengthens the native mixed-product/CSA composition gate on a market
whose initial curve economics have independently matched ORE. It is **not**
path-by-path ORE parity for this complete active mixed product book; model
parameters, exact-event policy, funding, CSA and credit remain explicitly
declared native inputs.
