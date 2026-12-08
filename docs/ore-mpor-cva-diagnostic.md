# ORE symmetric MPOR: source-bound predecessor and CVA

`build_ore_mpor_predecessor_xva` now implements the **configured native
Symmetric collateral convention**, not a future-mark closeout approximation.
This route starts from the producer and consumer XML, builds the source market,
calibrates and generates INGOT's own scenario paths and trade cube, and applies
cash VM and counterparty credit integration. No native output is consumed at run
time. `render_ore_mpor_netting_report` publishes the native netting exposure CSV
schema. The CVA diagnostic is not yet a complete multi-analytic `xva.csv`.

## Source and numerical contract

Raw fixture source: PythonORE `e2dff507ce68d30a8f23aa067f4a7112270bf635`,
ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab`. The selected inputs configure
1,000 Sobol Brownian bridge paths, seed 42, 290 two-week steps, five rate and four
FX factors, and the configured reporting currency and named CSA index. The
market fits 55 IR and 24 FX calibration targets. The two calibration roles
remain separate from the final simulation role: following the ORE
`CrossAssetModelBuilder`, the model is relinked before generation, and the
conditional market is reconstructed on each date's configured tenor grid.

The scoped source netting set's selected `pricing` `DefaultCurves` mapping
resolves the direct hazard-rate source quotes, recovery, calendar and day-count
configuration. The pinned fixture selects 1% flat direct hazard (11 quotes),
40% recovery and ACT/365 fixed; the source adapter uses QuantLib
`HazardRateCurve` and `BackwardFlat`. The active bilateral same-currency cash CSA
uses daily calls/posts, 14-day settlement lag, zero thresholds/MTA/spreads and
pathwise EONIA remuneration. Directional MTA, independent amount, non-daily
calls, external opening balance, mismatched currency, and genuine future
closeout modes are rejected by this bounded source route, not approximated.

Pinned native source `NettedExposureCalculator` selects default-date cube
values for `calculationType=Symmetric`. `CollatExposureHelper` delays the VM
transfer by MPOR (except `NoLag`, which is a separate convention). Thus
native `Symmetric` subtracts its lagged settled account from the **stored
already-deflated default-date NPV**. This historical coordinate convention is
isolated in `ore_mpor_symmetric`, leaving the general raw-mark economic
closeout kernel unchanged. It does not value a future default+MPOR mark or
divide by a numeraire again. Between source observations, daily account calls
and annualized index rates use the next observed date's values. Accrual and
settlement precede each new call, pending transfers reduce its shortfall,
receive/pay spreads follow the signed balance, and the account closes after
`min(portfolio maturity, last simulated date) + MPOR`. `BothPay` contributes
zero additional gap-flow amount. All 290 default observations are valid,
including the terminal date, because this mode does **not** require future
marks outside the producer horizon. True future-mark closeout is still a
separate raw closeout method requiring exact future marks and numeraires.

Artifact lineage v2 binds the ordered dates, paths, factor/stream/model/curve
fingerprints, portfolio/netting bindings and raw source hashes, together with
canonical big-endian float64 content digests over both raw/deflated cube grids
and daily numeraires. Construction and consumption recheck the content digest.
It detects changed numerical arrays even with identical axes/source labels;
it is not independent evidence of matching ORE.

## Fresh unchanged original input comparison (8 Dec 2026)

Both native entrypoints (`Input/ore.xml`, then `Input/ore_mpor.xml`) ran from a
separate copy of the twelve checked-in raw files. A recursive input diff was
empty after native execution. The diagnostic build is based on pinned ORE
`bf423b2bfe863914618ff8062a28c58038a0d0ab`; it contains prior diagnostic
instrumentation (including a collateral balance print) and completed the
producer in 43.28s and consumer in 6.64s. Executable SHA-256
`ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`.
The independently generated INGOT source adapter processed 1,000 paths and
290 events in 41.4s end to end in the measured run; no native files were read
until the external comparison.

| Metric | Fresh native comparison |
|---|---:|
| CPTY_A CVA | native 14,631.75; INGOT 14,631.745603360385 (same cents) |
| Stored trade marks | 870,000 future rows, all three trades correlation ~1 |
| Trade mark MAE | 0.000096, 0.000078, 0.000255; max 1.00 (native float32 rounding) |
| CSA index rate RMSE | 2.7064e-12 |
| Numeraire RMSE | 2.4285e-11 |
| Net cube | RMSE 0.21616; MAE 0.001234; max 116.1006 |
| EPE / ENE max difference | 0.03027 / 0.11116 |
| PFE / expected collateral max difference | 0.49807 / 0.11368 |
| Terminal net cube and collateral | zero, exact |
| Native netting exposure CSV | 291 rows; exact schema/date/time; Basel columns max 0.01 |
| Published EPE / ENE / PFE / expected VM max difference | 0.02 / 0.12 / 0.50 / 0.11 |

The largest net-cube difference is isolated to native sample 0/date 1. Source
`loadAggregationScenarioData` in `orea/cube/cube_io.cpp` calls `getline` twice
after the key metadata and drops the first data row (the first EONIA scenario
fixing). Its resulting zero accrual explains the 116.10 native collateral
outlier. INGOT intentionally retains the actual source-generated rate instead
of recreating the loader defect. This is an economic match for this original
CVA/CSA slice, not bitwise parity or evidence for other MPOR modes.

Independent native output SHA-256 records:

* `nocollateral/rawcube.csv`: `b8bd05b57647eb9e01297b5542e54de33bf3da0ce39502a1ac934b4de1e9cc90`
* `nocollateral/scenariodata.csv.gz`: `09e561f4f457ee25dd5f2bae15cf73c1ab269a83526a96beb30368a1463233fe`
* `vm_mpor/netcube.csv`: `91edd34a00a085ce12bc2c850a2fc364b886be6d63a1eedf0344f3aab7301d14`
* `vm_mpor/exposure_nettingset_CPTY_A.csv`: `f51e0cd560769f6a71c7186b0174124cc9128a18dcf54812cdf8b8829297ab9a`
* `vm_mpor/xva.csv`: `21f7f415ff029efd9b46be9250329bf193d5e0eb13922c6d5222e90b7b0b4380`

## Reproduction

```python
from pathlib import Path
from ingot.adapters.scenario_inputs.ore_mpor_predecessor import build_ore_mpor_predecessor_run
from ingot.adapters.scenario_inputs.ore_mpor_swaps import build_ore_mpor_predecessor_cubes
from ingot.adapters.scenario_inputs.ore_mpor_xva import build_ore_mpor_predecessor_xva
from ingot.adapters.scenario_inputs.ore_mpor_reports import render_ore_mpor_netting_report

case = Path("tests/fixtures/ore_mpor_predecessor/Examples/ExposureWithCollateral/Input")
run = build_ore_mpor_predecessor_run(
    case / "ore_mpor.xml", case / "ore.xml", max_fx_sigma=0.5, path_count=1000,
)
cubes = build_ore_mpor_predecessor_cubes(run)
result = build_ore_mpor_predecessor_xva(run, netting_set_id="CPTY_A", cubes=cubes)
print(result.adjustment.cva)
print(render_ore_mpor_netting_report(run, result))
```

This narrow typed diagnostic itself does not provide full `xva.csv` or native CLI dispatch. See the separate [original MPOR CLI report scope](ore-mpor-cli.md) for validated additional reports.
DVA, FVA, COLVA, trade marginal allocation, trade Basel exposure and other CSA
modes remain scoped out; the original native `xva.csv` displays other columns
although the selected input requests only CVA. The existing narrow typed CVA
diagnostic lists those unsupported analytics explicitly. Do not fill those
columns with invented zeros or infer parity from this test.
