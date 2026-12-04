# INGOT

INGOT is an independent Python implementation of selected linear rates/FX and
cap/floor pricing and XVA workflows behind an ORE-compatible file boundary.
It is deliberately separate from ORE and PythonORE: neither is imported by the
valuation runtime. Scope and staged acceptance criteria are in
[`docs/architecture.md`](docs/architecture.md).

## Install and run

Python 3.11+ is required. From a checkout, install with `python -m pip install -e .`.
Install from this local checkout; the PyPI project named `ingot` is an unrelated package.
The console entry point accepts the ORE XML file directly:

```sh
ingot path/to/Input/ore.xml
```

INGOT only supports explicitly implemented configurations. Unsupported trade,
analytics or convention inputs should fail closed rather than emit partial or
misleading reports. Deterministic EUR fixed/float swap pricing remains the only
end-to-end native-verified instrument. The current second-slice code adds typed
multi-trade and FX-forward valuation paths. The multi-swap NPV fixture passes
native comparison; the GBP/USD matrix remains under review because its NPVs do
not yet match native ORE. Current status and differences are in
[`docs/acceptance.md`](docs/acceptance.md).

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
```

This integration check requires a native ORE executable and is intentionally not
part of hosted CI. CI performs a clean editable install and the unit suite.
