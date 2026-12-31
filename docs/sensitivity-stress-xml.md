# Sensitivity and stress XML definitions

`parse_sensitivity_xml` and `parse_stress_xml` read strict subsets of the pinned
ORE `SensitivityAnalysis` and `StressTesting` input grammars. They return immutable
source definitions; they do not generate scenarios, run pricing, calibrate models,
convert to par sensitivities, or calculate a Jacobian.

The supported factor sections are discount, index, and yield curves; FX and
equity spots and volatilities; swaption and cap/floor volatilities. Qualifiers
remain original XML strings. Sensitivity definitions retain base and keyed
shift type, size, and scheme; curve tenor and volatility expiry, term, and strike
buckets; per-factor `IsRelative` and `ParConversion` requests; gamma and cross
gamma controls. Stress cases retain their `id`, all
simultaneous factor shifts, bucket values, and par shift flags. Original XML
fragments are included in `source_xml` fields. Unknown sections, fields, enums,
malformed numbers, and ambiguous shifts raise `RiskDefinitionError`.

The registry owner will resolve each `(family, qualifier, bucket)` source
coordinate to its canonical `RiskFactorKey`, using the registry's market and
index conventions. No key is inferred during parsing. Cross gamma filter names
also remain source strings until that resolution step. `ParShifts`,
`ParConversionExcludes`, and spreaded term structure flags are recorded as
requests, without claiming executable support. Recalibration and Jacobian
controls outside these native XML readers are rejected as unknown fields.

The grammar and field names were checked against pinned native ORE Engine
`bf423b2b`, `sensitivityscenariodata.cpp`, `stressscenariodata.cpp`, and small
input fragments in `Examples/Legacy/Example_15/Input/`.

## Executable ORE curve-node stress

The ordinary XML CLI accepts active NPV and stress together for the selected
term swaps and deliverable FX forwards against the reporting currency.
It selects the pricing role for the ordinary NPV report and resamples that
role onto the stress market's log-linear discount and index-forwarding
curve grids for BASE and every stressed trade value in non-spreaded mode.
Spreaded LogLinear/FlatFwd mode keeps the original curves for BASE and
multiplies their discounts by an interpolated discount ratio. It reports
relative discount factors and oriented spot ratios. Each curve shifts
continuous zero yields on its own source day-count clock, with flat weights
outside the shock tenor range and linear weights between shock tenors. FX
shifts follow the simulation grid's foreign-to-reporting spot convention.
The stress market and trade P&L CSVs include all three parts of a combined
scenario without bootstrapping changed raw quotes.

The supported market grid contains currencies, discount and term-index
grids, named benchmarks selected by the pricing role, and their reporting
FX spots. A term swap may name a same-currency benchmark through its
`discount_curve` envelope field. Separately configured stress engines,
custom scenario-reader inputs, and independently requested calibration
reports are outside this route. With `generateCashflows`, the
same scenario market evaluates the selected live swap coupons and physical
FX settlement flows. The stress cashflow report joins BASE and scenario rows
by trade, leg and contractual cashflow number. The integration witness compares both parallel and
nonaligned shocks against pinned native report hashes, and checks generation
rollback on an unrepresented FX cross.

### Aliased IR par stress

The XML CLI also prices a single absolute EUR IR par case on the default
pricing and simulation roles. Scope is plain fixed cashflows discounted on
one selected source curve aliased by the EUR discount and named index axes.
Both axes must request identical par targets on the same deposit and OIS
helper tenors. The LogLinear/FlatZero scenario grid uses the helpers'
latest-relevant dates. The shared inverter solves for native discount
ratios, refusing unbracketed or inconsistent targets. The transaction includes
the trade stress, market coordinates, repriced par rates and converted
zero-shock XML. Mixed par cases and cashflow reports on the aliased route remain outside
this scope.


### IR par stress with separate discount and forwarding curves

For plain EUR fixed-versus-IBOR swaps on the default roles, the solver also
accepts independently selected discount and term-forwarding curves. The
discount grid uses single-curve deposit/OIS helpers. The forwarding grid
uses vanilla IRS helpers whose cashflows are discounted using the solved
currency discount curve. Each grid uses its own latest-relevant dates.
Observed as-of fixings apply to native par helper repricing, and all targets
are checked again on the final scenario market before publishing.

With distinct curves, `generateCashflows` includes the live fixed and
floating coupons from the same BASE and stress markets. Observed and
projected fixings retain their contractual dates and reporting units.

For those live distinct-curve swaps, an explicit `cashflow/includePastCashflows`
also adds paid and excluded as-of coupons to the stress report. Paid floating
coupons require a source fixing. These rows keep the original leg and coupon
numbers, are shared by BASE and scenario, and do not enter NPV or P&L.
