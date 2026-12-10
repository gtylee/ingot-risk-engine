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

When the Exposure `Setup` selects `calendarAdjustment`, the shared source
resolver now retains and hashes that file with the other selected inputs.
Applying its date shifts is scoped to this LGM simulation-grid adapter; the
general market resolver does not apply calendar adjustments to every product,
curve helper, or option expiry. Those routes must continue to use their own
selected convention calendars unless they explicitly consume this file.

The adapter translates fixed one-factor Hagan LGM rates and cross-currency LGM
volatilities while retaining inactive calibration basket descriptors. The
selected CCS source route constructs configured market curves, including the
generic resettable cross-currency basis recipe, then fits the active IR and FX
baskets and binds those fits to the configured path grid. The native regression
checks the selected FX discount reference, factor order, path IDs, calendar
dates, deterministic replay, and the selected source curve's quote residual.
Other factor families or model types still fail closed. The separate fixed-
model path test supplies synthetic QuantLib flat curves; those curves do not
represent the original source market or a calibrated fit.

The implementation follows pinned ORE commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`: `crossassetmodeldata.cpp` for
factor ordering and model configuration, `crossassetmodelbuilder.cpp` for
parameter ordering, `correlationmatrix.cpp` for unspecified correlations,
`calendarparser.cpp` for calendar aliases, and the original Exposure XML files
listed in [the fixture manifest](../tests/fixtures/ore_exposure_model/README.md).
