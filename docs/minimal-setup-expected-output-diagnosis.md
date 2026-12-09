# MinimalSetup recorded cube comparison

Historical scratch artifact names in this note identify the recorded receipts; they are not distributed files or default runtime paths.

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The existing 50-path diagnostic was run and serialized to
`ingot-minimal-50-before-expected.npz` and its companion JSON
before reading any recorded output. The pinned native files were then read
from Git object `bf423b2b:Examples/MinimalSetup/ExpectedOutput/` using
`git show`. No recorded output is loaded by the pricing modules or used to
fit parameters. The 50 source Sobol paths align with native `Sample=1..50`
at INGOT path indices `0..49`; `Sample=0` is the ordinary time-zero row.
The pinned raw and net cubes have the same single-trade marks.

The ORE `CrossAssetModelScenarioGenerator` quotes the EUR discount and index
curves at scenario date plus each of twelve tenors. `ScenarioSimMarket`
places these quotes on a fixed tenor time grid from the original as-of date
and rebuilds log-linear discount curves with flat-forward extrapolation.
`ore_sampled_curve.py` implements that source rule in a separate sampled
observation route. The original direct-conditional route remains available.
Both retain exactly 81 Brownian steps. ORE `FixingManager::applyFixings`
backfills required coupon fixings from the later observation's index fixing;
the diagnostic records 40 such coupons.

| 50-path comparison | Direct conditional | Sampled tenors | Pinned native |
| --- | ---: | ---: | ---: |
| Mean absolute raw mark error, 4,050 path-dates | 32,838.26 | 32,591.02 | — |
| Largest absolute raw mark error | 697,788.79 | 697,114.94 | — |
| First-observation EPE | 78,186.12 | 77,796.44 | 77,148 |
| CVA | 19,747.88 | 19,716.03 | 19,538.43 |
| DVA | 24,612.80 | 24,583.52 | 24,467.79 |

The largest sampled mark error occurs at observation index 21, path index 41
in the zero-based INGOT array. The sampled route improves aggregate exposure
and CVA/DVA but leaves substantial pathwise errors. This does **not** establish
native path parity. A next source-grounded check is the calibrated native EUR
state process versus the independently fitted alpha schedule, followed by
coupon fixing and simulated curve values at selected observation dates. The
recorded cube has marks, not the latent model states or sampled curve quotes,
so the present evidence does not isolate state error from valuation error.

The 1,000-path sampled run uses the original requested sample count but has
no matching 1,000-path recorded cube in this Git object. It produced time-zero
NPV 1,335.21417664428, CVA 20,130.19727 and DVA 24,781.22107; these are
diagnostics only. No native executable was run.
