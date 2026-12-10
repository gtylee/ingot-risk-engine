# Ten currencies: fresh independent ORE comparison

The synthetic historical-style source is dated 2020-02-10 (not observed
market quotes). CAD, USD, EUR, GBP, CHF, JPY, AUD, NZD, SGD and HKD each have
selected OIS discount and local term projection curves, named indices and
explicit FX settlement conventions. Native ORE independently checks 170
calibration-pillar DFs and 2,418 helper payment DFs within its report
rounding. No source native marks are inputs to ordinary calibration,
deterministic valuation or independent stochastic generation.

A separate source-authored oracle book contains ten local term IRSs and nine
deliverable FX forwards, ten fixed (not fitted) rate factors, nine fixed FX
factors, a positive-definite 19-factor correlation matrix, two inactive-CSA
credit nets and explicit direct hazard quotes. One unused ATM swaption and
FX volatility quote per model component and explicit CMS index bases are
required by native ORE's model builder even with fixed coefficients.

## What is independently demonstrated

| Gate | Fresh evidence |
|---|---|
| Ordinary contractual valuation | All 134 signed coupon/FX-leg cashflow dates and keys match native ORE. Maximum CAD PV difference ~4.8e-10; all 19 ordinary NPVs within CAD4.67e-7. |
| Supplied external market revaluation | 64 paths × 10 future dates × 19 trades = 12,160 marks without native valuation inputs. Mean/max absolute CAD difference 0.003558/0.024996, including JPY. |
| Independent scenario generation | At 64 and 2,048 paths on ORE's quarterly grid, all foreign FX observations and domestic numeraires agree to floating-point precision; at 2,048 paths 4,915,200 moving discount and projection curve knots agree within the native scenario export's eight decimal places. |
| Independent valuation | At 2,048 paths, 389,120 future deflated trade marks and 40,960 future netting marks agree at native float32 storage and four-decimal CSV precision; as-of stored marks also agree. |
| Netting and credit | Net before exposure, native nearest-rank 95% PFE and source hazard survival endpoints. Exposure/PFE maximum error CAD0.0168 at 64 paths and CAD0.0165 at 2,048 paths (new CAD0.025 bound); both legal nets' CVA/DVA agree at native reported cents. |

The following public source-facing API accepts the raw ORE entrypoint and
builds its prices without ORE outputs. It keeps the existing typed native
exact-event API separate:

```python
from ingot.adapters.scenario_inputs.ore_fixed_linear_xva import (
    run_fixed_linear_ore_xva,
)

result = run_fixed_linear_ore_xva(
    entrypoint="case/Input/ore.xml",
    quantile=0.95,
)
print(result.xva)
```

The independent test creates candidate and native raw directories, verifies
identical input hashes, completes the candidate *before* creating any native
output, and checks inputs are unchanged. Source model settings use Exact
LGM, SobolBrownianBridge Steps JoeKuoD7, the ordered 19-factor axis and ten
quarterly observations. Quote FX state and settlement-normalised conversion
are distinct. Moving tenor discount nodes use the domestic generator clock
and fixed source-clock interpolation knots. The shared engine generates its
paths, moving state, coupon forecasts, fixing backfills and mark cubes;
source-specific selection is confined to the adapter. The initial simulated
stored cube is intentionally a ScenarioSimMarket mark, not the separate
ordinary NPV report.

### Genuine coupon convention discrepancy resolved

The former CAD0.622 first-observation JPY IRS difference was not rounding.
The pinned QuantLib `IborCouponPricer::initializeCachedData` advances the
coupon's forecast start on the **fixing calendar**, whereas standalone
`Libor::valueDate()` also adjusts to the joint financial-centre calendar.
The first coupon fixes 2020-08-06: the coupon forecast starts 2020-08-10 and
ends 2020-11-10; standalone index value/maturity dates are 2020-08-11 and
2020-11-11. On the 2020-05-11 scenario, the coupon is still projected.
On 2020-08-10, native `FixingManager::applyFixings` backfills the historical
fixing in [2020-05-11, 2020-08-10) using the current scenario's valid index
fixing on 2020-08-10 (standalone value/maturity 2020-08-12/2020-11-12).
Afterwards the observed fixing is held until payment. The source adapter
now explicitly selects the configured indexed coupon periods, preserving
standalone fixing economics and the existing optional at-par coupon mode.
The independent supplied-market importer uses the same generic QuantLib
coupon convention. The uniform CAD0.035 external-replay acceptance is
unchanged (the former exceptional CAD0.70 limit is removed). No fitted
adjustment is applied.

## 2,048-path same-grid comparison (CAD)

| Net | Metric | Native ORE (reported) | Independently generated INGOT |
|---|---|---:|---:|
| CPTY_A | CVA | 202.17 | 202.171650 |
| CPTY_A | DVA | 3227.29 | 3227.290832 |
| CPTY_B | CVA | 8315.80 | 8315.798587 |
| CPTY_B | DVA | 238.74 | 238.739933 |

The independent exact-event native Python API remains useful for richer
portfolios and closeout, but inserts genuine fixing/payment dates (23 dates
for this smaller book). The older 2,048-path comparison of **different**
grids obtained CVA/DVA 206.654/3227.287 and 8316.543/241.502 CAD on common
quarterly dates in the native exact-event lane. It is not pathwise parity,
and matching raw market inputs and seed alone do not establish equal paths
when the event grids differ.

## Acceptance boundary

This is a fixed-model, source-built, uncollateralized 19-trade local term
IRS/FX forward result. It does not claim active model calibration, overnight
coupons, cross-currency swaps, stochastic credit, active collateral or
full native ORE parity for the separate expanded 41-trade native notebook
experiment. The API returns typed marks/exposures/XVA; the original
composite ORE XML CLI report dispatcher still has separate market/analytic
scope guards and is not represented as a complete interchangeable CLI.
No tolerance was relaxed to establish the tested same-grid parity.

Run the selective, fresh native evidence:

```sh
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/native/ore \
  python -m pytest tests/integration/novel_multicurrency/test_ten_currency_oracle.py \
     tests/integration/novel_multicurrency/test_ten_currency_generated_parity.py -q
```
