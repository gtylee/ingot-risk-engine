# Original ORE Exposure LGM path input

`ingot.adapters.scenario_inputs.ore_exposure_model` resolves the active
simulation analytic, its model configuration, selected ORE market roles,
calendar adjustments and source identities from an ORE XML entrypoint.
`ore_exposure_paths` then accepts an explicit market snapshot keyed by the
resolved full ORE references and returns the shared `ScenarioPaths` contract
with the original ORE factor order, Sobol identity, selected market references
and source hashes.

The first supported source is the pinned original
`Examples/Exposure/Input/ore_measure_lgm_fixed.xml` configuration. It resolves
EUR, USD, GBP, CHF and JPY rates followed by USD/EUR, GBP/EUR, CHF/EUR and
JPY/EUR FX factors. Its Sobol configuration is seed 42, Joe-Kuo D7, Brownian
bridge, step ordering, and 1,000 samples. The four source process calendars are
resolved jointly and the pinned calendar adjustments are applied before the
242-month grid is built. The FX bindings preserve that the raw market quotes
are opposite the model-factor orientation.

The adapter translates only fixed one-factor Hagan LGM rates and fixed
one-factor cross-currency LGM volatilities. It retains inactive calibration
basket descriptors. A requested active calibration fails closed because
source swaption and FX-option quote construction is not implemented. Other
factor families or model types also fail closed instead of disappearing from
the factor axis.

Market construction remains a separate integration dependency. Callers must
provide the exact selected discount, forwarding and FX objects and the selected
role configuration identities. The path test supplies explicit synthetic
QuantLib flat curves for that boundary; those curves do not represent the
original source market or a calibrated fit. The tests verify reproducible
common random numbers, factor order, initial numeraires, an LGM bond martingale
and the analytic FX-forward mean within five Monte Carlo standard errors. They
do not claim native ORE execution or exposure-report parity.

The implementation follows pinned ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`: `crossassetmodeldata.cpp` for
factor ordering and model configuration, `crossassetmodelbuilder.cpp` for
parameter ordering, `correlationmatrix.cpp` for unspecified correlations,
`calendarparser.cpp` for calendar aliases, and the original Exposure XML files
listed in [the fixture manifest](../tests/fixtures/ore_exposure_model/README.md).
