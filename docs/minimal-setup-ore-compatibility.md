# MinimalSetup recorded EUR cube compatibility

`run_minimal_setup_ore_compatibility` is a separate, source-bound compatibility
adapter. It does not change INGOT's coherent-clock LGM sampler. The original
ORE `simulation.xml` omits `DayCounter`, so `ScenarioGeneratorData` uses
Actual/Actual ISDA for its 81 process steps. EUR calibration and the source
zero curves remain ACT/360. At the first observation, process time is
0.4972677595628415 while source curve date time is 0.5055555555555555.

`CrossAssetModelScenarioGenerator` moves the discount curve by process time,
but moves the EURIBOR forwarding curve by observation date. The adapter
reconstructs both sampled-tenor curves with those separate coordinates.
The three-factor JoeKuoD7/Steps Sobol stream retains its 81 steps; only the
EUR state is used to value this one EUR swap. ORE's `NPVCalculator` writes
`NPV * FX / numeraire` into `rawcube.csv`, so the compatibility result carries
both contractual raw marks and deflated cube marks with explicit units.

The independent 50-path raw-input run was serialized to
`/private/tmp/ingot-ore-compat-50.npz` before comparison with Git object
`bf423b2b:Examples/MinimalSetup/ExpectedOutput`. Sample IDs 1–50 map to
zero-based paths 0–49. No recorded output is read by the runtime adapter.

| Comparison | Result |
| --- | ---: |
| Cube cells compared | 4,050 |
| Mean absolute mark difference | €0.00338612 |
| Largest mark difference | €0.06220991 |
| EPE max absolute difference, 81 observations plus t0 | €0.49134802 |
| ENE max absolute difference | €0.49776133 |
| PFE max absolute difference | €0.52845497 |
| Computed CVA / recorded CVA | €19,538.4287457 / €19,538.43 |
| Computed DVA / recorded DVA | €24,467.7884689 / €24,467.79 |

The mark residual is at recorded CSV rounding/float32-sized precision; this
evidence supports parity for the **bounded 50-path EUR cube and endpoint
exposure/CVA/DVA calculation**, not for all MinimalSetup analytics. The
separate 1,000-path source-count run has no corresponding recorded cube in
this Git object. It produced CVA €19,958.5839074 and DVA €24,672.5481113.
The original joint GBP/FX scenario market and report routing remain separate.

The existing `ingot` command exposes the raw 1,000-path source route through
an explicit compatibility option:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m ingot \
  /Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input/ore.xml \
  --minimal-setup-compatibility \
  --pinned-input /private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input \
  --diagnostic-output /private/tmp/ingot-minimal-setup-cli
```

It validates the unchanged original and companion source inputs before
publishing `npv.csv`, `flows.csv`, `curves.csv`, and separate
`ingot_compatibility_*` cube, exposure, and manifest files. The cube column
states `EUR/numeraire`; the manifest records ACT/ACT-ISDA process time,
ACT/360 source curve time, source/model/stream fingerprints, requested
analytics, and unavailable report details.

The ordinary one-argument `ingot Input/ore.xml` route now recognizes only the
exact packaged original by its raw XML digest. It derives the GBP/FX and credit
builder input from those same raw files by validating all four `libor`
selectors and changing only those selector values to the sole `default`
configuration, with a required normalized XML digest. It then runs the
existing 1,000-path ORE-coordinate compatibility XVA diagnostic and publishes
supported deterministic reports plus `ingot_compatibility_xva.json` and
`ingot_compatibility_exposure.csv` under the configured `Output` directory.
Run it with:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m ingot \
  /Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input/ore.xml
```

The command also writes `todaysmarketcalibration.csv` and
`todaysmarketcalibration_cashflows.csv`, computed from the same raw input
files. The latter contains the native header only because the selected four
yield curves are direct-zero curves with no rate-helper cashflows. The
calibration manifest records the four yield curves, EURGBP FX volatility,
both swaption volatility objects, and zero helper rows. The command still
exits with status 2 and names simulation and XVA as the remaining blocked
analytics. Its manifest sets `ordinary_request_complete` to false; these files
do not claim unchanged ORE acceptance or native joint simulation/XVA parity.
No companion checkout or expected output is read by this route.

The ordinary route uses `run_minimal_setup_ore_compatibility`, which follows
the source `simulation.xml`: Actual/Actual ISDA process times, ACT/360
calibration and curve times, sampled-tenor discount/forward curves,
pro-rata-calibrated EUR LGM, and the 81-step Sobol Brownian bridge stream
(JoeKuoD7, Steps ordering, seed 42, 1,000 paths). Its raw and deflated cube
array digests, source model/curve fingerprints, and stream fingerprint are
written to the diagnostic manifest. The 50-path prefix regression verifies
that those first paths and cube marks are identical to the first 50 paths in
the 1,000-path run.

The earlier €20,627.30 CVA came from the separate
`run_minimal_setup_swap_xva` diagnostic: ACT/365F time, direct conditional
curves, INGOT at-par model calibration, a union event grid, and a PCG64 stream.
That result uses a different model and path sequence from the source-compatible
route, so pathwise comparison across those two engines is not valid. The
ordinary CLI now computes its source-compatible CVA from the same engine that
produces the compatibility cube; the 1,000-path raw rerun is the parity check.

The earlier [sampled-tenor diagnosis](minimal-setup-expected-output-diagnosis.md)
measured raw mark values against deflated cube values on an ACT/360 process
grid. Those residuals remain useful as evidence of the coordinate and unit
error; they are superseded for the recorded-cube comparison by this adapter.
