# Wider-currency source validation

This test expands the five-currency stochastic portfolio with **actual
source quotes**, not fabricated curve/volatility inputs. Native ORE is
an independent verifier only. Both engines start from separately copied,
hashed raw inputs and INGOT runs first. New contractual notionals,
directions, rates and dates are deliberate test obligations. Results
below are reporting precision; they are not claims about live markets.

## Six currencies, 2016 source, verified

Pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab`, source
as-of 5 February 2016. EUR, USD, GBP, CHF, JPY and SEK. The existing
raw market includes SEK6M and EURSEK, so the test adds an explicit SEK6M
single-curve discount and projection selection and EURSEK FX role to
the selected configuration, not new quotes. The explicit SEK FX
convention reproduces native's usual two-day joined EUR/SEK calendars
and Following settlement; fresh native comparison before/after that
explicit binding gives identical report rows. Native also produces
identical reports with empty and explicit self DiscountCurve.

| Fresh ordinary source comparison | INGOT | Native | Coverage/error |
|---|---:|---:|---|
| 12 local term IRS, six currencies | 0.462s | 0.320s | 12 NPV rows, 272 cashflows; max absolute base NPV error 4.13e-7, local 5.10e-7, base cashflow PV 6.98e-10, local 5.96e-8 |
| Five deliverable forwards versus EUR | 0.426s | 0.311s | 5 NPV rows; max base difference 2.77e-7; native selected notional currencies and cent-rounded amounts align |
| Two SEK-only term IRS, empty single-curve discount | 0.401s | 0.305s | 2 NPV/36 cashflows; max NPV 4.30e-7; local PV 4.66e-9 |

The wider inputs exposed three generic issues: missing standard short
CHF-LIBOR tenors, incorrect rejection of empty DiscountCurve on a
standard self-projecting swap helper, unsupported aliases on FX
advance calendars. Source fixes follow native conventions rather than
currency-specific trade pricing. A separate issue selected the report
notional by lexical currency order; the native physical-forward engine
compares actual legs at the fair forward exchange rate. The tests now
require economically selected JPY and SEK notionals and reject an
apparently plausible but incorrect NPV report metadata value. Numeric
limits account for native printed decimal precision. Timing is one
short warm paired run, not a benchmark claim.

The original shared source does not supply a complete **selected six
currency XVA model configuration**; raw SEK option quotes on their own
do not establish calibration basket, volatility roles and correlations.
No broadened six-currency XVA parity is claimed.

## Fourteen currencies, 2025 Products source, native-valid stretch

Pinned same source commit's `Examples/Products/Input`, as-of 10 February
2025. Native calibration and pricing consume original supplied market
and fixings CSV (fixings include an artificial-data comment). A new
portfolio contains 14 local swaps and 13 EUR/foreign physical FX
forwards, across AUD, CAD, CHF, CLP, CNY, CZK, EUR, GBP, HKD, JPY, MXN,
NOK, SEK and USD. Three counterparties, varied directions, notionals,
maturities and local index families. Fresh native ORE status zero,
**27/27 trades**, 352 cashflows, approximately EUR120.17 million
combined first-leg notionals and total NPV EUR190,592.754062. Native
wall time 16.02 s.

This is **not** yet an INGOT fourteen-currency pass. Original mixed
requested output rejected unrepresented active NPV parameters. An
otherwise equivalent ordinary pricing variant without optional
additional-results reporting exposes unsupported `infcalibration`
market selector. A separately verified rates/FX role projection
preserves original economics; normalized CSV serialization preserves
all ordered quote/fixing fields and values. Even an EUR/USD-only
version then reaches `EUR-EONIA` native explicit fallback curve recipe
without a conventional helper segment reference. Other broader
native families include AUD-BBSW, regional overnight and term
indices, and calendar conventions beyond the currently supported
selected source. These are explicit source coverage gaps; do not
invent curves, silently omit trades or mark them economically accepted.

The modern Products input has no supplied six/fourteen-currency
simulation model: its supplied swaption market quotes are EUR/USD.
No fourteen-currency XVA comparison is valid without independent
model/volatility configuration.

Run the opt-in checks from the installed test environment:

```sh
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/pinned/ORE \
  python -m pytest tests/integration/novel_multicurrency/test_wider_currency_cases.py
```

The two modern-scope tests are intentional fail-closed checks with
fresh successful native evidence, not xfails masking numerical
failures. When the relevant native source capabilities are
implemented, update these tests to require new correct reports.

## Configured calendar and index registry

The joint native rates/FX model is parameterised by an ordered currency set,
not by a five-currency roster. Every model currency has its own discount
curve, model parameters and explicitly oriented foreign/reporting FX
factor; each local floating swap selects a named index and a projection
curve. A supported calendar token is resolved from an explicit source
registry, shared by schedule and simulation-grid compilation. Unknown
calendars are not replaced by a weekend-only calendar.

The convention factory accepts selected ORE `IborIndex` and
`OvernightIndex` declarations, even for a previously unknown index family,
when the currency is supported by QuantLib and the specified calendar,
clock and roll are implemented. A term declaration requires a positive
tenor, settlement lag, calendar, day count, business-day convention and
end-of-month flag. An overnight declaration has the named currency/family,
calendar, day count and settlement lag; it has no term roll or EOM.
Explicit declarations take priority over default named-index constructors.
ORE normalises the declaration period (for example 7D to 1W, 12M to 1Y);
the selected canonical ID then binds that declaration exactly. Duplicate
canonical declarations are rejected. A noncanonical selected alias that
would otherwise discard a configured declaration is explicitly rejected,
not silently renamed or assigned default economics.
No calendar or day count is inferred from an index name. QuantLib's
process-global fixing names distinguish explicit source ID and convention
economics, preventing collisions between unlike declarations.

Validated scopes:

- Standard named-index defaults now include additional QuantLib-backed
  AUD, CAD, NZD, HKD and regional families. The independent 10- and
  11-currency native typed LGM tests include actual AUD-BBSW, CAD-CDOR,
  NZD-BKBM, HKD-HIBOR and ZAR-JIBAR floating coupons (as applicable),
  separately configured projection curves, FX forwards and two legal
  netting sets. They compare t0 values to independent QuantLib coupon
  dates and discounted cashflows, raw/deflated marks and manually computed
  exposure/CVA/DVA; deterministic zero-volatility carry and seeded replay
  are also tested. This is synthetic configured-source validation, not
  native ORE XML parity for every currency.
- Typed standalone deposit, FRA/swap and ordinary compounded OIS helper
  recipes resolve selected index definitions before default lookup.
  Raw ordinary ORE helper builds and a custom ZAR term swap use explicit
  configuration, with independent QuantLib node, fixing and price checks.
  A custom Canadian overnight definition also calibrates independently.
- Process calendars use the shared registry, copy the actual holiday and
  weekend policy, support explicit holiday/business-day overrides without
  mutating the base QuantLib calendar, and handle leap-year as-of dates.

Specialized native QuantExt calendars/indexes (including MYR and PHP
calendar versions that differ from the current QuantLib classes), unsupported
day counts and the broader original fourteen-currency Products XML recipe
remain explicit scope boundaries. The native Python API now accepts an
immutable `IndexConventionRegistry` with explicit term or overnight index
declarations. Standalone yield calibration binds the selected declarations
into its helper receipts and transports the registry with the dated market.
Ordinary deterministic native swap pricing supports those term and compounded
overnight coupons. The native stochastic local term-swap/FX-forward route
and frozen-model built-node/spot AAD use the same selected term declarations;
this is independently checked for a custom GBP index and a simultaneous
USD known-family override, with actual QuantLib cashflow/history checks,
NumPy/Torch path and exposure comparisons, and fresh common-random-number
central bumps. A custom ZAR ordinary XML fixture also passes the typed
native adapter and then the native term-swap scenario path with an explicitly
supplied model. This is not direct specialized ORE Exposure XML parity.

Simple compounded native overnight coupons now have independent QuantLib
conditional repricing tests on their exact daily fixing grid (both historical
and projected asof, distinct coupon/index clocks and mixed-currency FX
conversion). The sparse native initial-node/spot AAD graph uses the same
daily compound geometry and is separately verified by fresh native
common-random-number bumps, including marks after the final released
fixing. Broader raw ORE Exposure and model/quote adjoint policies remain
separate. Specialized exercise/CSA/capfloor/bond and
quote/model-calibration AAD routes are not automatically generalized by the
registry. Unsupported combinations reject the new registry rather than
silently using a default index. See [the native API guide](native-python-api.md)
for the transport contract and supported paths.

Fresh native ORE C++ and INGOT runs on three separately copied, byte-identical
synthetic raw input sets also verify the configured index behaviour. The
native source commit is the pinned revision above. No native output is used
by INGOT. All published cashflow keys match; row ordering differs, so rows
are paired by trade, leg and cashflow number. Native NPV is printed to six
decimal places.

| Raw configured declaration / selected index | Cashflow keys | Native NPV | INGOT NPV |
|---|---:|---:|---:|
| ZAR-LOCALTERM-6M / ZAR-LOCALTERM-6M | 4 | 1004.432573 | 1004.43257262908 |
| USD-LIBOR-7D / USD-LIBOR-1W | 55 | 1110.827797 | 1110.82779734161 |
| USD-LIBOR-12M / USD-LIBOR-1Y | 3 | 893.514428 | 893.514428233353 |

All three cases have exactly equal displayed cashflow amounts and maximum
absolute cashflow present-value discrepancy about `1.01e-10` currency
units; rate and discount-factor differences are below native printed
precision. The USD cases deliberately select the canonical names and use
noncanonical declaration IDs to establish the intended precedence.
