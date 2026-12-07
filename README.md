# INGOT

INGOT is an independent Python implementation of selected linear rates/FX and
cap/floor pricing behind an ORE-compatible file boundary. It also contains
bounded LGM/FX factor simulation, one pathwise EUR swap slice, pure exposure
and CVA/DVA kernels, and discrete same-currency cash collateral/closeout. These
do not constitute a calibrated scenario market or a full production XVA
workflow; collateral closeout has a separate exact-date deflation type but no
CVA/DVA integration. ORE simulation XML is parsed into definitions, not executed.
INGOT is deliberately separate from ORE and PythonORE: neither is imported by
the valuation runtime. Scope and evidence are in
[`docs/architecture.md`](docs/architecture.md).
Discrete collateral mechanics and their limits are in
[`docs/collateral-mechanics.md`](docs/collateral-mechanics.md).

## Install and run

Python 3.11+ is required. From a checkout, install with `python -m pip install -e .`.
Install from this local checkout; the PyPI project named `ingot` is an unrelated package.
The console entry point accepts the ORE XML file directly:

```sh
ingot path/to/Input/ore.xml
```

Command-line behavior and the fresh native Example 51 output inventory are in
[`docs/cli-compatibility.md`](docs/cli-compatibility.md).

INGOT only supports explicitly implemented configurations. Unsupported trade,
analytics or convention inputs should fail closed rather than emit partial or
misleading reports. Recorded native comparisons pass for EUR swaps,
multi-trade portfolios, GBP/USD forwards, non-flat EUR and GBP/USD OIS curves,
and the EUR normal cap/floor fixture. The cap/floor flow-PV tolerance is scoped
to that fixture and documented with its QuantLib version residual. The
deterministic evidence is fixture-specific. Scenario and exposure limits, plus
current tolerances, are in [`docs/acceptance.md`](docs/acceptance.md) and
[`docs/architecture.md`](docs/architecture.md).

## Validation against native ORE

Native ORE is a test oracle only. Keep the input fixture free of `Output/` and
`ExpectedOutput/` files. `scripts/compare_native.py` stages independent copies of
the raw fixture, runs native ORE and INGOT as separate fresh processes in
separate temporary directories, and compares generated reports after both
runs. It writes a JSON provenance record (input hashes, executable/version,
commands, tolerances and report comparison results) in the native run directory.
No reference-output path is supplied to the INGOT process.

The report comparator checks ordered column schemas, keyed row identities,
duplicate-key multiplicity and all non-numeric fields exactly. Numeric tolerances
are explicit: absolute error must be no greater than `atol + rtol * abs(reference)`.
The comparison utility is not used from the runtime.

```sh
python scripts/compare_native.py \
  --fixture tests/fixtures/minimal_eur_swap \
  --native-ore /path/to/ore

python scripts/compare_native.py \
  --fixture tests/fixtures/multi_swap \
  --native-ore /path/to/ore

python scripts/compare_native.py \
  --fixture tests/fixtures/fx_gbp_usd \
  --native-ore /path/to/ore

python scripts/compare_native.py \
  --fixture tests/fixtures/eur_ois_bootstrap \
  --native-ore /path/to/ore

python scripts/compare_native.py \
  --fixture tests/fixtures/gbp_usd_ois_bootstrap \
  --native-ore /path/to/ore

python scripts/compare_native.py \
  --fixture tests/fixtures/eur_cap_floor \
  --native-ore /path/to/ore
```

This integration check requires a native ORE executable and is intentionally not
part of hosted CI. CI performs a clean editable install and the unit suite.
