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

**Remaining blockers for general native completeness:** The typed native
serializer does not implement nested additional instruments or a product/
engine field allowlist. The raw-source deterministic report route now connects
the parsed NPV configuration, supported pricing results, and serialized
additional-result fields through the CLI, including selected FX pricing
metadata. That scoped route does not establish completeness for all products
or reports; simulation and portfolio-detail artifacts remain gated in the
comparison below.

The scoped raw BFRR ordinary-CLI comparison now matches all 49 native
`additional_results.csv` fields by key and type. It also retains two
independently checked 37-pillar curves, a zero forward residual, and a
€0.000022 option residual. The 1% absolute BFRR bump is 2038.606553 versus
2038.603033. FX-forward `valueDate` is serialized as a string, and the three
native `PricingConfig*` fields are populated from the selected source pricing
configuration. These are scoped report and curve checks; the same CLI route
still reports simulation and portfolio details as `UNSUPPORTED`, so this is
not a complete XVA or portfolio acceptance.
