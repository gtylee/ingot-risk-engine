# Standard rate-helper source conventions

The selected ORE swap convention controls the fixed leg schedule and named
IBOR index. In pinned ORE `bf423b2bfe86`, `YieldCurve::addSwaps` passes the
index's fixing days to the vanilla QuantLib helper (the null settlement-days
override), not the day token embedded in the market-data quote ID. The quote
identifier still binds the instrument, currency and tenor. Omitted
FixedCalendar/FixedConvention use the index rather than a country-specific
default. Explicit source IborIndex overrides are applied to the resolved index.

Generic term helpers and the ordinary CCS raw curve path share standard
SwapRateHelper/FraRateHelper construction. Curve coupon mode is explicit and
scoped; ambient QL evaluation date and IborCoupon policy are restored after
the complete curve build, including the cashflow ledger. The native ORE
source default is at-par. The ordinary helper API also supports indexed
coupons. Composite Exposure calibration still requires at-par mode rather
than silently reusing its specialized at-par closures under indexed mode.

For simple single-pillar bootstrap curves, the supported native pillar
choices are LastRelevantDate (also LastRelevantPillarDate) and MaturityDate
(also MaturityPillarDate). Native adjacent duplicate selection KeepFirst and
KeepLast and segment priority/minimum-distance selection are applied before
bootstrapping. ThrowError remains a failure for duplicate pillars. KeepAll
with actual duplicate dates, start/no/multiple pillars, and specialized
recipes requiring a different global solver remain explicitly unsupported.
Published pillars and frozen discount nodes use the actual helper pillar
coordinate, not the latest possible instrument cashflow.

An explicit FloatFrequency in an ORE Swap convention selects the
QuantExt SubPeriodsSwapHelper, not a vanilla SwapRateHelper. QuantLib-Python
1.44 does not expose that helper or its coupon type. INGOT therefore resolves
the actual fixed and floating payment schedules plus underlying term-index
observation dates with QuantLib, and performs a bounded scalar log-discount
bootstrap on the selected self or external discount curve. Both native
Averaging and Compounding coupon accumulation are implemented; the same
prepared observations supply independent quote repricing and the native
helper ledger. The bounded recipe supports an optional nonoverlapping
deposit/FRA prefix and one terminal subperiod segment. Global/multiple-pillar
solvers and pre-as-of accrued/historical-fixing dependencies fail explicitly.
Native curve calibration forecasts today's fixing even when a conflicting
today value is subsequently loaded from the source fixing file; the solver
does not read unrelated ambient IndexManager histories.

## Independent proof

`tests/integration/test_native_term_helpers.py` independently stages changed
raw source files and runs pinned native ORE C++. The term projection curve
uses a separate discount curve; quotes carry a 5-day label although the
named index fixes in 2 days. Missing fixed calendar and roll convention use
native index defaults. Two conflicting 1Y quote labels exercise KeepLast.
Both at-par/LastRelevant and indexed/MaturityDate runs match the three native
pillar discounts and every helper cashflow coordinate and amount within
native publication rounding. Fresh annual-pay/6M-index Averaging and
Compounding variants also match, including a deposit/FRA prefix, 15-month
stub, and a conflicting today fixing in the source file. The ordinary generic and CCS raw paths consume
the same raw source inputs; neither reads native outputs at runtime.
