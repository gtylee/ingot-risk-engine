# Additional NPV results report contract

`ingot.reports.additional_results.render_additional_results` serializes
explicit, already computed `AdditionalTradeResults` into the separate
`additional_results.csv` contract. It leaves the existing NPV CSV unchanged.
The ordered header is `#TradeId,ResultId,ResultType,ResultValue`. Trades sort
by ID. Within each trade, trade metadata sorts by result ID before instrument
results sort by result ID. A nonempty instrument result map receives an
`instMultiplier` row. Doubles use fixed decimal precision, six by default;
the pinned Exposure NPV inputs request 12 through
`additionalResultsReportPrecision`. Booleans are lowercase, dates ISO, and
strings retain their value.

The schema comes from pinned Engine `bf423b2bf`,
`OREAnalytics/orea/app/reportwriter.cpp::writeAdditionalResultsReport` and
`OREData/ored/utilities/parsers.cpp::parseBoostAny`. Product key spellings come
from `OREData/ored/portfolio/swap.cpp`, `fxforward.cpp`, and
`QuantExt/qle/pricingengines/discountingfxforwardengine.cpp`. The raw
`Examples/Exposure/Input/ore_{swap,fx,capfloor,ccs}.xml` files request
`additionalResults=Y` and precision 12; the NPV analytic registers the
additional report under `additional_results`.

The bounded contract accepts a one-fixed, one-floating, same-currency `Swap`
for `DiscountingSwapEngine` and a physical `FxForward` for
`DiscountingFxForwardEngine`. The swap requires start date, ISDA fields, both
leg NPVs, the first future payment's amount, date, notional and rate on each
leg, the floating index and spread, and fixed-leg PV01 and ATM forward. The
FX forward requires its trade and engine fields plus two typed cash flows;
each `cashFlowResults` vector element becomes a numbered `cashflows` row.
The cash-flow text contains fixed-precision amount, currency and pay date.
Required values must be supplied from priced artifacts. Empty placeholder
reports, unknown keys, unsupported engines, nonfinite numbers, incorrect
types, and duplicate trade IDs fail closed.

**Remaining blockers for native completeness:** ORE may emit more trade,
instrument, nested additional-instrument, coupon, vector and matrix rows.
Cap/floor and cross-currency swap product engines are not admitted. INGOT does
not yet populate this contract from its pricing engines or route
`additionalResults=Y` through the CLI. Thus the four Exposure configurations
remain gated; this serializer makes no native report parity claim. No native
ORE run or output was used here.
