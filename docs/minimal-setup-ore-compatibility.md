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
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m ingot.cli \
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
analytics, and unavailable report details. This option is diagnostic. The
one-argument CLI remains closed for the original simulation and XVA request.

The earlier [sampled-tenor diagnosis](minimal-setup-expected-output-diagnosis.md)
measured raw mark values against deflated cube values on an ACT/360 process
grid. Those residuals remain useful as evidence of the coordinate and unit
error; they are superseded for the recorded-cube comparison by this adapter.
