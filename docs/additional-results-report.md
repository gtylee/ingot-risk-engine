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

The current bounded contract accepts two-leg `Swap` results for
`DiscountingSwapEngine` and physical `FxForward` scalar results for
`DiscountingFxForwardEngine`. Required leg NPVs or FX engine fields must be
supplied; empty placeholder reports fail. Unknown keys, unsupported engines,
nonfinite numbers, incorrect types, and duplicate trade IDs fail closed.
It accepts only scalar `double`, `bool`, `date`, and `string` result types.

**Remaining blockers for native completeness:** ORE may emit many more
trade, instrument, nested additional-instrument, coupon, vector, matrix, and
`cashFlowResults` rows. The FX engine emits `cashFlowResults` for a live
forward, which this subset rejects. Cap/floor and cross-currency swap product
engines are not admitted. INGOT does not yet populate this contract from its
pricing engines or route `additionalResults=Y` through the CLI. Therefore the
four Exposure configurations remain gated; this contract alone makes no
native report parity claim. No native ORE run or output was used here.
