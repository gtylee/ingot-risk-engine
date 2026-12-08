# Broader mixed rates/optionlet and money-market source books

Independent stress portfolios use pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`,
seed 829 and 128 paths on the genuine 81-future-date cross-asset model grid.
All three inactive counterparties are represented. The books contain multiple
currencies and heterogeneous notional amounts, strikes, maturities, positions
and substantial same-net offsets: not a replay of a single original example.
First pass below is on INGOT main `95cad32`. Separate raw copies have matching
hashes before and after execution; candidate runs before the native oracle.
Native status zero alone is insufficient: every native NPV identity and XVA row
must also be present. No native data/output enters the INGOT runtime.

| Book | Source scope | NPV | Cashflows | Raw marks | Net marks | XVA rows | Candidate/native wall time |
|---|---|---:|---:|---:|---:|---:|---|
| FRA/average ON | 8 FRAs in 5 currencies; USD and EUR average OIS pairs | 12 exact | 140 | 124,428 | 31,107 | 15 exact | 15.74s / 4.17s |
| Cap/floor/IRS | 9 vanilla caps/floors from 3 surfaces, 5 currency-local IRS | 14, max 1.01e-6 | 335 | 145,166 | 31,107 | 17 exact | 15.94s / 6.37s |

The optionlet book tests distinct EUR/EUR6M, USD/USD3M and GBP/GBP6M source
surfaces, negative EUR floor strikes, long/short pairs with different strikes,
notional amounts and same-net offsets. The local IRSs cover EUR, USD, GBP, CHF
and JPY. For the supported first-pass book, JPY uses an explicitly contractual
TARGET payment calendar and the GBP cap/floor coupon day count is written A365F.
The FRA book includes 3M and 6M term periods and a JPY 1.3bn notional; its EUR
and USD averaged overnight pairs have spread, signed position and notional
differences. Each book aggregates cross-product netting on common paths.

Keyed cashflow PV residuals: 4.30e-9 (FRA) and 7.10e-7 (optionlets), with
cap/floor coupon differences at ten-decimal report precision. All dense raw
and net cube keys match. Maximum raw/net differences are 0.0078/0.0079 (FRA)
and 0.125/0.125 (optionlets; one float32 ULP at EUR 1.224m). The comparison
bounds trade marks by one native float32 step plus decimal serialization;
net marks use constituent rounding budgets to handle near-offset portfolios.
All 82 dates in every net/trade exposure report reconcile within the native
cent/integer report display precision. All 51,840 aggregation-scenario cells
in each book align to 1.1e-10. Sparse cube keys are exact for the FRA book;
optionlet-only extra rows are subnormal (<1e-40), and all values on the key union
must satisfy float32 plus sub-billionth absolute precision. This is a numerical
comparison, not byte parity for every report field. Runtime includes raw market
build, calibration, pricing, paths and publication; no performance claim beyond
these specific runs.

## Independently established first-pass blockers

The original optionlet stress book (14 trades) is completely valid in native
ORE with `JP` payment calendar on JPY IRSs and `A365` for GBP optionlets (6.40s),
but first-pass INGOT rejects the calendar. The alternate TARGET/A365 book also
prices natively (6.31s), but first-pass INGOT rejects that day-count alias. These
are **generic convention ownership gaps**, not absent economic capability:

- Native `calendarparser.cpp` maps JP/JPY to `ql.Japan`. The generic cashflow
  schedule calendar already does too; the older market schedule alias resolver
  used by the mixed term-swap adapter does not.
- Native A365 and A365F are the Actual/365(Fixed) convention. The common day-count
  resolver knows A365, while the older ordinary cap/floor converter does not.

Two genuinely expanded product shapes also complete in native but fail closed
in first-pass INGOT:

- Add a 15th USD collar already carrying seasoned/paid coupons to the optionlet
  book. Native all 15 trades and XVA complete (6.45s); mixed vanilla cap/floor
  reader rejects the two strikes. The standalone original cap/floor/collar
  route is not evidence for mixed collar support.
- Add a 13th **compounded** USD overnight swap to the FRA/average ON book.
  Native all 13 trades and XVA complete (4.41s); the source-selected FRA/ON
  pathway explicitly requires averaged overnight. Shared standard index and
  path architecture can be extended later; don't reinterpret compounded as
  average.

Tests encode each source boundary with native completeness and candidate
fail-closed checks, not a broad expected failure masking unrelated regressions.
As soon as a stretched source succeeds, it must satisfy full keyed report parity.

Reproduce: `INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_tough_capfra_books.py`
with pinned native ORE source/executable available. No core changes in this
first-pass validation commit.

## Shared convention follow-up

Both first-pass convention gaps are closed without editing either source
book. The common calendar resolver now owns the previously supported
regional names, including native JP/JPY/Japan/JPTO/JPN, and source-selected
joint-calendar holiday semantics. Market, cashflow and cap/floor callers
resolve the explicit source calendar rather than infer it from trade
currency. Cap/floor consumes the common day-counter resolver for its existing
Actual/360 and Actual/365(Fixed) clock families; unknown names and other
unvalidated day-counter families still fail closed. Native amended/custom
calendars are not implied supported by this change.

Fresh independent native runs on both unmodified source variants:

| Explicit source variant | INGOT/native wall time | Flows | Raw/net marks | XVA |
|---|---|---:|---:|---|
| JP payment, A365 coupon | 16.063s / 6.270s | 335 | 145,166 / 31,107 | 17 exact |
| TARGET payment, A365 coupon | 15.888s / 6.250s | 335 | 145,166 / 31,107 | 17 exact |

Both passed the same full keyed report comparison as the first-pass book,
including all 14 NPVs, 51,840 scenario cells, all net/trade exposure dates
and sparse cube values. Maximum raw/net cube residual 0.125/0.125 remains
native float32 rounding, not a fitted adjustment. The two alias tests now
require complete success rather than allow an expected rejection. Focused
unit regression: 175 passed; architecture findings: zero. The mixed collar
and compounded overnight shapes remain explicit source capability boundaries.

## Mixed seasoned collar follow-up

The unchanged native-valid 15-trade collar book now completes. Its one
source leg produces at most one cap and one floor component. The existing
normal optionlet kernel prices the components, and the existing conditional
LGM contract prices cap-minus-floor on the common paths. Native published
collar cashflows use floor-minus-cap, with the payer instrument's opposite
NPV sign. Settled coupons are omitted, preserving original coupon numbering,
and the accrued amount uses the contract day counter and actual fixing.
The narrower standalone request compiler still rejects a collar rather than
silently discard one strike. Premiums, dated strikes and unsupported
gearing/reset/schedule terms remain outside this scope.

Fresh independent original collar run: 1 native integration test passed
(INGOT 16.595s, native 6.891s), all 15 NPVs within 1.01e-6, 360 cashflow
rows with PV residual <=7.1e-7, one cap volatility differing by 1e-10 at
report precision, 155,535 trade and 31,107 net cube rows (max 0.125,
native float32 rounding), 18 XVA rows exact, complete exposure and scenario
and sparse cube comparison. Focused regression: 48 existing unit tests
plus the two new strike-identity and settled-coupon-numbering tests passed.

## Compounded overnight follow-up

The original 13-trade compounded stress book now completes without any
changes to the raw portfolio. The source product compiler selects each
floating leg's native IsAveraged flag (default false) and current-period
in-arrears convention (native default true). Explicit in-advance
observation periods, lookback/cutoff, included spread compounding and
other unrepresented terms still fail closed. The daily fixing schedule and
native scenario-grid fixing backfill are shared. The averaged mode keeps
the Takada weighted observations plus future log discount ratio; the
compounded mode multiplies accrued daily factors by the future conditional
discount ratio, subtracts one, annualizes using the index accrual and
applies the source spread. Coupon payment accrual remains distinct.
No deterministic rate approximation is substituted for stochastic marks.

Fresh unchanged source comparison: INGOT 15.404s / native 4.324s,
13 NPVs, 176 cashflows, 134,797 raw and 31,107 net marks
(max residual 0.0078/0.0079, native float32 rounding), all 16 XVA rows exact.
All exposure dates, 51,840 scenario cells and sparse cube values pass the
same keyed parity checks. The previous expected-failure test is now an
unconditional native comparison. Explicit source mode and in-advance guard
are tested, as are hand-calculated two-path past/future compounded and
averaged coupon values with distinct coupon and index accrual clocks.

Final mandatory compounded integration: 1 passed in 20.90s (INGOT
15.377s / native 4.310s). Focused source, scenario and report regression:
46 tests passed. Architecture findings: zero.

The common cap/floor and FRA/overnight source-fixing loader now enforces the
same native CSVLoader cutoff before calibration and at ordinary/path pricing.
With implyTodaysFixings=Y, raw as-of observations are ignored; N with a
loaded as-of observation or an explicit fixing cutoff remains unsupported
until calibration helper fixing history is fully represented. A fresh
compounded book with an appended, deliberately extreme 0.04 as-of
FedFunds observation and Y still reconciles all 13 trades, 176 flows,
16 XVA rows and complete cubes against independent native ORE. Both that
mutated book and unchanged compound fixture passed (2 native tests, 41.30s).
46 focused regression/guard tests passed; architecture findings zero.
