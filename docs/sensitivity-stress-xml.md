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
curve grids for BASE and every stressed trade value. Each curve shifts
continuous zero yields on its own source day-count clock, with flat weights
outside the shock tenor range and linear weights between shock tenors. FX
shifts follow the simulation grid's foreign-to-reporting spot convention.
The stress market and trade P&L CSVs include all three parts of a combined
scenario without bootstrapping changed raw quotes.

The supported market grid contains currencies, discount and term-index
grids, and their reporting FX spots. Named benchmark yields, separately
configured stress engines, spreaded and par shocks, custom scenario-reader
inputs, stressed cashflows, and independently requested calibration reports
are outside this route. The integration witness compares both parallel and
nonaligned shocks against pinned native report hashes, and checks generation
rollback on an unrepresented FX cross.
