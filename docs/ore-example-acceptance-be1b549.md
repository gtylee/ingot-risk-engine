# Original ORE Examples acceptance on `be1b549`

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The validation source is the committed original ORE tree at `bf423b2bfe863914618ff8062a28c58038a0d0ab`. The 11 selected `ore*.xml` entrypoints were staged from hash-checked raw dependencies only. The ordinary `python -m ingot` CLI ran with `INGOT_NATIVE_ORACLE` unset, `PYTHONPATH` pointing only to INGOT source, and no staged `ExpectedOutput`, cache, or PythonORE source. Recorded output was read from the pinned ORE commit only **after** the CLI finished. No native ORE executable ran.

## Original requested analytics

One of 11 original entrypoints, `Legacy/Example_51/Input/ore.xml`, passed a complete report manifest for its active NPV and cashflow analytics. It selected the original `Swap_Euribor` and `Swap_OIS` trades; the manifest has two NPV rows and 308 cashflow rows, with exact schema, nonempty unique typed keys, finite required numeric values, and hashes. This is original pricing acceptance for that bounded case. It requests no sensitivity or XVA analytic.

The other ten originals remain unsupported. Their **first** blockers are below; removing one guard does not imply that all later pricing or analytic work is supported.

| Original entrypoint | First blocker |
| --- | --- |
| `CurveBuilding/Input/ore_discountratio_eur.xml` | `Markets.eqcalibration=default` |
| `MinimalSetup/Input/ore.xml` | `Markets.lgmcalibration=libor` |
| `Exposure/Input/ore_fx.xml` | `Markets.lgmcalibration=collateral_inccy` |
| `Exposure/Input/ore_fra.xml` | Same |
| `Exposure/Input/ore_capfloor.xml` | Same |
| `Exposure/Input/ore_ccs.xml` | Same |
| `Exposure/Input/ore_swaption.xml` | Same |
| `ExposureWithCollateral/Input/ore_mpor.xml` | Same |
| `CurveBuilding/Input/ore_consistency_ois.xml` | `Markets.lgmcalibration=ois` |
| `MarketRisk/Input/ore_sensi.xml` | `Markets.lgmcalibration=collateral_inccy` |

The bounded matrix contains no accepted original sensitivity or XVA case. Unsupported requested analytics are recorded separately for each case. Its top-level harness `PASS` means all 11 were classified; `numerical_acceptance_status=NOT_ACHIEVED` for the full matrix.

Numerical acceptance requires an actual applicable comparison. With comparison flags disabled, the runner reports `NOT_RUN`; a recorded `NOT_APPLICABLE` result is also not evidence. Example 51 can still report bounded `PASS` from its post-run recorded-output comparison. That diagnostic is not fresh matched native acceptance, which remains `NOT_RUN` because this runner does not invoke the ORE executable.

## Recorded comparison, after execution

Example 51's two NPV rows are **byte identical** to pinned `ExpectedOutput/npv.csv`. Its 308 cashflow rows match all 25 recorded fields in order; the maximum absolute numeric gap is `2.1009327610954642e-9` against the existing `1e-8` comparison bound. INGOT emits 27 cashflow columns: the extra `EffectiveFloorVolatility` and `EffectiveCapVolatility` fields are both `#N/A` on every row. The recorded comparison has source and actual SHA-256 hashes and never supplies reference data to the pricing subprocess.

The separate six-case raw-swap gate against pinned PythonORE `79525e96ba022b4a15893132bcf72ef634cf1c9d` passes 6/6 with 261 cashflow rows. Its largest NPV gap is `3.6103006095800083e-7` EUR against the declared `5e-7` bound. That gate does not establish PythonORE parity for Example 51 or XVA.

Reproduce with `/private/tmp/pythonore-venv/bin/python` (QuantLib 1.44):

```bash
env -u INGOT_NATIVE_ORACLE -u PYTHONPATH /private/tmp/pythonore-venv/bin/python -B \
  scripts/run_ore_examples_fast.py \
  --inventory /private/tmp/ore-examples-inventory-816ab15.json \
  --compare-recorded --timeout 90 \
  --output /private/tmp/ore-examples-original-recorded-be1b549.json
```

The inventory contains 398 original entrypoints, including 336 in its rates/FX subset. Source hashes, staged file hashes, exact commands, report schemas and keys, and per-case status are in the JSON report. The inventory artifact is `/private/tmp/ore-examples-inventory-816ab15.json`; the separate six-swap report is `/private/tmp/pythonore-six-be1b549.json`.
