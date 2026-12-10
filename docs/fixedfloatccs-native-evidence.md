# Fixed/float cross-currency curve source evidence

This note records the pinned ORE economics, a fresh native run for
`ore_fixedfloatccs.xml`, and the INGOT source-term kernel at
`ingot.market_builders.fixed_float_cross_currency`. The XML adapter in
`exposure_ccs_yield_cross_currency.py` resolves the raw segment, convention,
quote terms, index, curves, currencies, fixings, and spot, then calls the
kernel through the public report route.

## Source-selected roles

The raw curve configuration selects `TRY-IN-USD` as a TRY curve with an empty
same-currency discount dependency. Its sole `CrossCurrency` segment is
`Cross Currency Fix Float Swap`; its convention selects TRY fixed annual
coupons and `USD-LIBOR-3M` floating coupons, and its FX spot is
`FX/RATE/USD/TRY`. The helper uses `USD1D` as the USD discount curve and
`USD3M` as the USD projection curve. The configured pricing market maps USD
discounting and FedFunds to `USD1D`, USD 3M forwarding to `USD3M`, TRY
discounting to `TRY-IN-USD`, and `USDTRY` to the same raw spot quote. The
native helper is `QuantExt::CrossCcyFixFloatSwapHelper`; its source is
`OREData/ored/marketdata/yieldcurve.cpp` and
`QuantExt/qle/termstructures/crossccyfixfloatswaphelper.cpp` at ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`.

The helper starts on 2016-02-09 after the two-business-day settlement lag and
builds ten annual maturity pillars from 2017-02-09 through 2026-02-09. ORE
constructs the fixed and 3M floating schedules from the convention and quote
terms, includes initial and final notional exchanges on both legs, projects
USD coupons on `USD3M`, discounts USD flows on `USD1D`, and solves the quoted
fixed TRY rate against the USD leg using the cross-currency swap engine and
the explicit USD/TRY spot orientation. A matching builder must preserve those
roles and helper flows; it must not infer currency or curve names from this
example's ID.

## Fresh native evidence

ORE 1.8.15.0 was run from a raw-input-only copy with the pinned executable.
Base inputs produced one `SWAP_TRY_FIXED_USD_FLOAT` NPV of `0 USD`. The
`TRY-IN-USD` curve report contains 240 sample dates; native helper output
contains ten quote pillars and 315 helper cashflow rows. At the 5Y helper
pillar (2021-02-09), ORE reports discount factor `0.61467548`; its monthly
curve report sample on 2021-02-05 is `0.615311044763566`. The first 1Y helper
has a 2017-02-09 pillar, quote `0.1084`, and discount factor `0.90233757`.
Its captured coupon and exchange flows include four USD floating periods and
one TRY annual fixed period.

Two separate raw-input perturbations were then run, each in a clean staging
tree:

- Raising the trade's fixed TRY coupon from `10.47%` to `10.57%` while leaving
  calibration quotes unchanged changes NPV from zero to `38,107.231579 USD`.
- Raising only the 5Y `CC_FIX_FLOAT_SWAP` calibration quote from `10.47%` to
  `10.48%` changes the trade NPV to `-3,810.373903 USD` and the reported TRY
  discount factor at 2021-02-05 by `-0.0003410487244920324`.

Raw input hashes and native output files are kept outside the repository under
`/tmp/ingot-ci-staged-v2-1208/next-fixed-float-ccs-native/`,
`next-fixed-float-coupon-only/`, and `next-fixed-float-quote-only/`. No native
source checkout files were modified.

## Candidate implementation comparison

The kernel constructs the ORE fixed and floating schedules with QuantLib,
values each actual coupon and initial/final exchange on its configured
currency curve, converts the USD leg with the ORE spot-settlement discount
ratio, and solves one log-linear TRY discount node per quote with the shared
bisection primitive. Future coupons use the shared
`ql_ibor_coupon_projection_period(..., at_par=True)` date resolver and forecast
from the index value date to the adjusted coupon accrual end. This matches
ORE's `IborCouponPricer::initializeCachedData` at-par branch in the pinned
QuantLib source. It returns a `DiscountCurveNodes` snapshot, helper pillars,
and typed cashflow groups. Against a fresh native rerun, the maximum absolute
candidate/native DF difference across 240 samples is `4.10e-14` (2020-02-05).
The 5Y pillar DF is `0.6146754769` in both runs; on 2021-02-05 the native and
candidate DFs are `0.615311044763566` and `0.615311044763599`.

The source-only candidate also responds to independent perturbations. A +1bp
5Y calibration quote moves the candidate's 2021-02-05 DF by
`-0.000341048724478`, vs native `-0.000341048724492`. A +10bp receive-fixed
coupon on the 10m USD 5Y portfolio trade changes candidate PV by
`+38,107.2316 USD`, matching the native change to the report precision.

## Public source route

The XML integration dependencies were cherry-picked as `281c9efd`
(`12ec4e59`) and `09124bef` (`88d83e3f`). The fixed/float-specific route is
selected from active analytics, the cross-currency portfolio, configured
pricing roles, and the selected raw `Cross Currency Fix Float Swap` curve.
It builds configured USD helper curves from raw quotes, bootstraps the TRY
curve, values the original CCS schedule, and writes NPV, cashflow, curves,
and requested calibration reports.

I reran the pinned native executable and `python -m ingot
Input/ore_fixedfloatccs.xml` from separate copies of the same raw base,
+10bp coupon-only, and +1bp 5Y quote-only inputs. All six runs exited
successfully. Each public run wrote one NPV row, 29 cashflow rows, 240 curve
rows, and 288 requested rate-calibration rows. Native and public reports
produced:

| Case | Native ORE NPV (USD) | Public INGOT NPV (USD) | Change from base: ORE / INGOT |
| --- | ---: | ---: | ---: |
| Base | 0.000000 | 0.000000 | — |
| +10bp trade coupon | 38,107.231579 | 38,107.231579 | 38,107.231579 / 38,107.231579 |
| +1bp 5Y calibration quote | -3,810.373903 | -3,810.373903 | -3,810.373903 / -3,810.373903 |

The public curve's maximum sampled DF difference is `4.10e-14` in each case.
The quote-only 2021-02-05 TRY DF moved by `-0.000341048724478` in the public
run and `-0.000341048724492` in native ORE. Fresh raw input copies and
generated reports are under `/tmp/ingot-ccs-atpar-native-runs-1210/` and
`/tmp/ingot-ccs-atpar-public-runs-1210/`.

I reran the typed source adapter against the raw native XML and a copy of the
raw market file with only the 5Y quote increased by 1bp. The source adapter
repriced all ten quote pillars with maximum absolute quote residual
`8.33e-17`; the 2021-02-05 TRY DF moved from `0.6153110448` to
`0.6149699960` (`-0.0003410487`). All ten helper pillars match native to
printed precision.

The initial `125.33 USD` baseline gap came from forecasting a regular USD3M
index tenor through 2019-05-13 instead of using the at-par coupon forecast
end of 2019-05-09. Pinned QuantLib source
`ql/cashflows/couponpricer.cpp` computes `fixingEndDate_` by backing up from
the coupon accrual end by the index fixing lag, then advancing back on the
fixing calendar; `IborCoupon::indexFixing()` passes this end date to the
specialized `IborIndex::forecastFixing(valueDate, endDate, time)` overload.
The old candidate called one-argument `index.fixing(fixingDate)`, which uses
the index's standard tenor maturity. The first future 5Y helper coupon
therefore forecast 2019-02-07 to 2019-05-13, producing `0.0143507937` instead
of ORE's `0.0143496510` for the coupon period 2019-02-11 through 2019-05-09.
The CCS helper now uses the existing at-par projection-period resolver; the
candidate fixing matches native at `0.0143496510`, and sampled TRY DFs and
public trade NPVs now match native. This is a generic schedule-date correction,
with no fitted tolerance or market-specific adjustment.

The portable Python runtime (CPython 3.12, QuantLib-Python 1.44)
does not expose ORE's `CrossCcyFixFloatSwapHelper`; the available ORE SWIG
binary is CPython 3.13 only. Thus the independent source-term implementation
is used. The public route now completes the CCS fixture. Its source candidate
hook requires role-resolved `Yield/USD/USD1D` and
`Yield/USD/USD3M` curves in its available-curves mapping and the selected
`FX/USD/TRY` spot mapped to the raw `FX/RATE/USD/TRY` quote.
