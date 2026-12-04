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
