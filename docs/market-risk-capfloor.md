# Original MarketRisk cap/floor optionlet risk

The four source cap/floor contracts use a common source-derived normal
bicubic term-volatility strip. The numerical kernel now also serves the
existing USD Exposure diagnostic, rather than duplicating its bootstrap.
The source `DiscountCurve` for stripping can differ from the pricing
discount curve; source-selected index projection and discount curves are
resolved independently. No native results enter runtime valuation.

The original EUR and USD surfaces contain 144 and 228 raw term quotes,
respectively. The index-tenor helper strips have 39 and 79 optionlet
pillars. Every quoted term helper reprices within 7e-18 unit PV. Native
`alignPillars` replaces simulation expiries by the configured shift
expiries, while retaining simulation strikes. The aligned simulated
surface is LinearFlat in fixing time and strike. Shift hats are applied
on unadjusted expiry times and source strike coordinates, separately from
the adjusted dates used for volatility interpolation.

Independent source-only ORE 1.8.15.0 selected original MarketRisk run:

| Trade | INGOT | Native | Native raw rows |
|---|---:|---:|---:|
| CAP_EUR | -7179.57 | -7179.57 | 50 |
| FLOOR_EUR | 78683.49 | 78683.49 | 59 |
| CAP_USD | -12692.72 | -12692.72 | 23 |
| FLOOR_USD | 29884.50 | 29884.50 | 28 |

All 160 native raw sensitivity rows match at the printed currency
precision for base NPV, delta, gamma and converted trade-currency values.
Thirty optionlet volatility axes per currency use semantic positive
absolute shifts. ORE's `storeShiftData` conflates flattened simulation
key indices (7 strikes) and scenario label indices (5 strikes): some
native CSV displayed shifts are zero, and others display another node's
base vol. These report-only overrides are explicit and never alter the
semantic shift or calculation. Native term-volatility par conversion is
not asserted by this raw-risk checkpoint.

## Native par term-volatility conversion

Each configured optionlet sensitivity expiry/strike has a native cap or floor
par helper (`MakeCapFloor`, first caplet excluded). The helper uses the same
source-aligned simulation discount and projection curves, constructs its
native (out-of-the-money) instrument type at the base state, and then implies
flat normal volatilities from the simulated optionlet curve. The native
NewtonSafe solver uses a 1e-6 volatility accuracy, initial guess 0.01 and
explicit normal-volatility brackets; we reject an unresolved quote rather
than silently using the initial guess.

The source-derived block preserves the exact 112×112 aligned rate Jacobian
and adds 60 term-volatility helper axes. Own-currency discount and projection
nodes also affect those par cap/floor quotes. Volatility shifts cannot affect
rate par instruments, and another currency's optionlet surface cannot affect
a helper. The complete 172×172 system has condition number 99.54 and maximum
linear solve residual 4.66e-10. It is assembled using source bumps and solved
without forming an inverse. Against independent native:

- All 60 flat normal par volatility base quotes agree within 3.11e-12.
- All 148 native par sensitivity rows for the four cap/floor trades match
  reporting-currency and trade-currency printed cents. The largest difference
  from the rounded native reporting-currency values is 0.004996.
- `tests/fixtures/ore_market_risk_capfloor` captures only the 148 selected
  independent par report rows and their producer/source provenance, because
  the older saved ORE example does not include a par sensitivity CSV. The
  fixture is used by tests only; calculation has no access to it.

The raw valuation's `par_complete=False` refers to its own rate-only
placeholder output. Consumers must call `build_market_risk_capfloor_par` and
use its coupled block, or merge that block with the other source-identical
mixed-asset par contributions. Do not publish the raw placeholder as native
term-volatility par conversion.

### Exact normal volatility quote identity

The ordinary quote closure, normal optionlet bootstrap and configured
MarketRisk cubic source all use one decoder for ORE normal cap/floor quotes.
A selected absolute strike has explicit `0/0` ATM/relative flags, with the
source index tenor and optional exact named index. Invalid modes (ATM,
relative, malformed flags) are rejected, not mapped to an absolute strike;
ATM surface requests remain unsupported until their distinct calibration
semantics are implemented. Explicit index mismatch, currency mismatch,
non-native compact quote syntax and duplicate economic coordinates also
fail closed. A surface identifier itself does not imply its currency.

### Stripping discount role must bind the actual built market

The selected volatility configuration's `DiscountCurve` is an independent
source role. Both ordinary and MarketRisk source parsers require exactly one
`Yield/<currency>/<curve-id>` reference and one corresponding configured
same-currency yield definition. The ordinary linear optionlet route currently
has only the selected pricing discount handle; it explicitly rejects a
separate stripping role rather than substitute the pricing curve. Its typed
calibration spec carries the exact reference and stripping verifies snapshot
and built-market identity/provenance before numerical calibration. The
MarketRisk cubic route can build a distinct source stripping dependency (as
in the original USD surface) and records that typed reference.

The shared cubic-refactor regression was investigated using independently
rendered reports before and after the refactor: all 1,624 row keys/order
matched; 31 coupon amount fields differed by at most 2.05e-12. The only
numerical change was the initial bisection lower bound from the established
positive `1e-8` to zero. The established detailed-report caller now supplies
its original positive lower bracket through a generic numerical solver
parameter, while the MarketRisk caller retains its independently validated
zero lower bracket. Both share the same economic strip and no source values
or fitted corrections. The original byte-identical additional-results
report is restored; no report fixture hash or expected value was altered.
