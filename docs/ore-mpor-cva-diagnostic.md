# ORE MPOR CVA diagnostic

`build_ore_mpor_predecessor_xva` composes the pinned ExposureWithCollateral
inputs with the existing LGM swap pricer, source-index collateral ledger,
collateralized closeout kernel and shared closeout CVA integrator. Its report is
intentionally a netting-set CVA diagnostic, not an ORE `xva.csv` replacement.

## Resolved source scope

The raw fixture is pinned to PythonORE commit
`e2dff507ce68d30a8f23aa067f4a7112270bf635` and ORE source commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. The selected run specifies 1,000
Sobol Brownian bridge paths, seed 42, 290 two-week steps, EUR as model and
reporting currency, and five rate plus four FX factors. It does not configure
equity or commodity processes. If either family is added, the predecessor
builder rejects the input before projecting an incomplete market; this
IR/FX-only diagnostic does not claim full ORE factor coverage or path parity.

The adapter resolves the netting set's counterparty through the selected
`pricing` `DefaultCurves` mapping. It reads the named curve definition, CDS
calendar, quote keys, recovery quote and dated market values from the original
files. The pinned market maps `CPTY_A` to `Default/USD/CPTY_A_SR_USD`: 11 direct
hazard quotes from 0Y through 30Y, each 1%, and 40% recovery. The curve is
built with QuantLib's `HazardRateCurve` (`BackwardFlat`), using the selected
ACT/365 fixed clock and ORE's default extrapolation setting (enabled in the
pinned source; an explicit `false` is respected). Its USD label is preserved;
the selected dimensionless default probabilities are applied to EUR exposure.

The selected CSA is active bilateral EUR cash collateral with EUR-EONIA
remuneration, daily calls and postings, a 14-calendar-day MPOR, zero thresholds,
zero MTA and zero spreads. The initial VM is derived from the predecessor's
source-priced opening netting mark. Future EONIA fixings come from the selected
projection curve on the generated LGM paths. Between model updates, the
collateral ledger uses the next source update as the flat-interpolation rate and
applies the pinned ORE daily-compounding rule.

`ActualDate` plus `BothPay` is retained from the source request. Pinned ORE's
netted exposure code excludes payments inside the gap under `BothPay`, so the
closeout gap-flow amounts are explicitly zero with that source policy recorded.
Closeout marks are read at the exact `default + 14 days` date and collateral is
frozen at default. Every simulation date after as-of is considered as a default
event; an event is included only when its exact closeout date is present in the
generated daily mark horizon. The final simulation date is omitted here because
its 14-day closeout is beyond that horizon. The result and CSV record the
generated horizon end, last supported closeout date, and each omitted
default/closeout date pair. The adapter does not extend or extrapolate marks past
the generated horizon.

Each generated cube carries the versioned `ore-mpor-predecessor-cubes-v2`
lineage. It binds scenario identity and ordered path IDs, exact grid and daily
date axes, trade/netting assignments, factor and stream order, model/grid/curve
fingerprints, and the raw source SHA-256 closure. A canonical big-endian float64
content digest covers the grid and daily raw/deflated marks and daily numeraires;
the artifact digest includes that numerical digest. Cube construction and
consumer validation recompute it, rejecting a changed mark array even when all
source files, labels and axes are unchanged. The consumer also reconstructs the
source/configuration identity from the selected run. This is an integrity
checksum, not independent proof that the generated marks match native ORE.

The source requests CVA only; DVA and FVA are rejected if enabled. DVA, FVA,
COLVA, trade marginal allocation, and the full Basel exposure report remain
outside this diagnostic. Those unsupported analytics are listed in the result
and CSV rather than implied by the CVA value.

## Reproduction and evidence

Use the explicit PythonORE virtual environment and run the focused test:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m pytest -q \
  tests/unit/adapters/scenario_inputs/test_ore_mpor_predecessor.py \
  -k 'source_hazard_curve or actual_predecessor_cva or unsupported_factor_family'
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m pytest -q \
  tests/unit/adapters/scenario_inputs/test_ore_mpor_artifact_lineage.py
```

To reproduce the full predecessor calculation and CVA through the adapter:

```python
from pathlib import Path
from ingot.adapters.scenario_inputs.ore_mpor_predecessor import build_ore_mpor_predecessor_run
from ingot.adapters.scenario_inputs.ore_mpor_swaps import build_ore_mpor_predecessor_cubes
from ingot.adapters.scenario_inputs.ore_mpor_xva import build_ore_mpor_predecessor_xva

case = Path("tests/fixtures/ore_mpor_predecessor/Examples/ExposureWithCollateral/Input")
run = build_ore_mpor_predecessor_run(
    case / "ore_mpor.xml", case / "ore.xml", max_fx_sigma=0.5,
    path_count=1000, run_id="mpor-xva-1000-20261207",
)
cubes = build_ore_mpor_predecessor_cubes(run)
result = build_ore_mpor_predecessor_xva(run, netting_set_id="CPTY_A", cubes=cubes)
print(result.adjustment.cva)
```

The resulting `MporCvaDiagnosticRow` is rendered with
`render_mpor_cva_diagnostic`; it contains the computed CVA, event/path counts,
factor scope, run/measure/clock and random-stream identity, source/configuration
and artifact digests, terminal horizon coverage, and unsupported analytics. It
deliberately has no placeholder FVA, DVA, COLVA or trade allocation values.

On 7 December 2026, the full 1,000-path run produced netting-set CVA
`EUR 21,848.59637866789` over 289 default events. The 55 IR target maximum
absolute price residual was `3.5311198409715416e-12`; the 24 FX target maximum
absolute price residual was `2.220446049250313e-16`. The stream identity was
`ql-sobol-bridge-steps-joekuo-d7-v1`, seed `42`. The final supported default
was 5 March 2027 with closeout on 19 March 2027. One terminal two-week default
interval is omitted because no later scenario mark exists. That omission remains
explicit in the diagnostic; we do not flat-extrapolate terminal exposure or
claim full-horizon CVA coverage without matching source/native evidence.

The raw source provenance digest for that run was
`954c7ec363aa989c971e80babf7f703a9b46dac8356e4d40d0ab0ddeafa18a96`. The full
file hash mapping is carried by `OreMporPredecessorXva.source_sha256` and can be
recreated from the checked-in pinned fixture.

The saved historical report at
`/private/tmp/gordon-csa-paired-20261204-10/Examples/ExposureWithCollateral/Output/closeout_mpor/xva.csv`
is not a same-input gate. Its matching input copy differs in two of the 12
selected source files: `ore.xml` requests `NoLag` and uses a different producer
layout, while `simulation.xml` changes the grid and requests `StickyDate` with a
closeout lag. The saved report also contains a `GBPUSD_FWD_1Y` row while the
matching raw portfolio file contains only three swaps, so its output provenance
is not established by that input copy. Its reported CVA is retained as
historical context only; no residual against it is accepted. No native
executable output is read by the adapter, and no new ORE run is part of this
checkpoint.
