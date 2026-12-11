# Additional NPV results report contract

`ingot.ore_definitions.npv.parse_npv_report_config` reads the pinned NPV
analytic settings `active`, `baseCurrency`, `outputFileName`,
`additionalResults`, and `additionalResultsReportPrecision`. Its defaults
match the pinned Engine source: false for the two switches, unset currency and
filename, and six decimal places. It accepts the exact `parseBool` spellings
and rejects duplicate or unrecognized NPV parameters. The four raw Exposure
sections `ore_fx.xml`, `ore_capfloor.xml`, `ore_ccs.xml`, and
`ore_swaption.xml` all request NPV active, `additionalResults=Y`, `npv.csv`,
base currency EUR, and precision 12.
When `outputFileName` is absent, `resolved_output_file_name` follows ORE's
`OutputFileNameMap` fallback and returns `npv.csv`; `base_currency` retains
only the NPV parameter value, since a top-level setup currency can override it.

`render_configured_additional_results` applies those parsed switches and
precision to the separate `additional_results.csv` report. The ordered header
is `#TradeId,ResultId,ResultType,ResultValue`; the existing NPV CSV is not
changed. Rows sort by trade ID, then trade data, instrument results, and coupon
results, with fields sorted by result ID. A nonempty instrument result map
receives `instMultiplier`. Doubles use fixed decimal precision, booleans are
lowercase, dates ISO, and strings retain their value.
The config parser accepts precision values within ORE's signed `Integer`
range, while this Python formatter guards against precision above 1000.

The source-bound `populate_fx_forward_additional_results` implementation is
in `ingot.adapters.report_inputs.fx_forward_additional_results`. It maps the supported physical
`FXForward`, its compiled `EvaluatedFXForward`, and the corresponding
`BuiltMarket` into the strict FX-forward field manifest. It binds the native
builder's sold/bought currency order, requires direct spot and both dated
discount curves, and checks evaluation factors against those curves. Its scope
is the domain terms INGOT currently accepts: default physical settlement,
default sold-currency payment, and no trade-level discount-curve override. It
populates fields from existing market and evaluation inputs; physical cash-flow
rows retain the engine's bought-leg then sold-leg order. It does not add an
ORE pricing run or imply parity for the full Exposure FX portfolio.

There are two typed serialization surfaces. `render_additional_results`
retains the stricter field manifest for a one-fixed, one-floating,
same-currency `Swap` on `DiscountingSwapEngine` and a physical `FxForward` on
`DiscountingFxForwardEngine`. It requires the source fields documented in the
original bounded contract. `render_native_additional_results` accepts
explicit result maps for other trade and engine outputs, including cap/floor,
CCS, and swaption results, and validates their value types against the subset
of `parseBoostAny` implemented here: int, size in the pinned writer's int
range, double, string, date, bool, vector<double>, vector<Date>,
vector<string>, and vector<CashFlowResults>. Vector values become indexed
rows with scalar `ResultType`; cash flows use the pinned `amount currency @
date` text. This is a serializer for already computed values, not an engine
adapter or a product-specific semantic whitelist. It does not calculate or
infer results.

The schema and config semantics come from pinned Engine `bf423b2bf`,
`OREAnalytics/orea/app/reportwriter.cpp::writeAdditionalResultsReport`,
`OREAnalytics/orea/app/oreapp.cpp`,
`OREAnalytics/orea/app/inputparameters.hpp`, and
`OREData/ored/utilities/parsers.cpp::parseBoostAny`. Product key spellings are
available in `OREData/ored/portfolio/swap.cpp`, `fxforward.cpp`, `capfloor.cpp`,
and `swaption.cpp`, and the FX forward engine source. The NPV analytic
registers the separate report as `additional_results`.

Required values must be supplied from priced artifacts. Empty placeholder
reports, nonfinite numbers, incorrect types, and duplicate trade IDs fail
closed. For native-type rows, matrix, array, currency, map-valued results,
boolean vectors, and vector strings containing delimiters are not accepted.
Empty native vectors are rejected by default. An explicit
`preserve_empty_vector=True` marker supports only an empty `vector_double`,
which the pinned writer serializes as one blank `double` row at index `[0]`.
The original Exposure cap/floor adapter narrows this marker to the source
`effectiveCapletVols` and `effectiveFloorletVols` fields. The pinned QuantLib
null-real sentinel is emitted as an empty scalar or vector value; a null
`CashFlowResults` amount follows the native `? currency @ date` format.

**Remaining blockers for native completeness:** The typed native serializer
does not implement nested additional instruments or a product/engine field
allowlist. The strict FX-forward adapter covers one supported physical product
from existing compiled inputs; INGOT does not yet connect NPV configuration,
pricing, and report output through the CLI. Thus these four configurations
have a parsed parameter contract and a bounded serializer contract, but the
complete portfolio reports remain gated. No native ORE executable or output
was used here.

The separate raw BFRR ordinary-CLI check has a narrower result: its NPV rows
match the independent native report within the recorded tolerance, while its
`additional_results.csv` is only a computed supplemental report. In the
recorded two-trade comparison it contains 43 rows versus 49 native rows,
including the three native `PricingConfig*` fields per trade that are not yet
emitted by this route. Its `valueDate` is typed as `date` by INGOT and as
`string` by the pinned native writer. Therefore the supplemental report is
not claimed as row- or type-equivalent; this does not change the independently
verified 37-pillar curve checks or the scoped NPV result. The same CLI run
reports simulation and portfolio details as `UNSUPPORTED`, so it is not a
complete XVA or portfolio acceptance.
