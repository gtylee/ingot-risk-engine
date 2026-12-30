# Standalone examples and installed-wheel checks

These scripts use explicit synthetic inputs unless a specific source fixture
is stated. Most are teaching demonstrations rather than ORE parity gates.
The helper modules do not run standalone valuations. For a guided sequence
see the [notebooks](../notebooks/README.md), and for the distinction between
native typed APIs and scoped source XML see [current status](../docs/current-status.md).

Run the files below from the repository root with INGOT installed. Use the
module form shown for the ten-currency example to resolve its sibling
`examples` helper. The check script uses an isolated copy of these same files.

| Command | Dependency and check |
| --- | --- |
| `python examples/native_python_pricing.py` | Base; exact documented first swap, USD 9,133.22 and 5 contractual cashflows. |
| `python examples/native_python_xva.py` | Base; 512-path synthetic GBP bilateral XVA, raw quote risk and calibration residuals. |
| `python examples/native_equity_option.py` | Base; explicit spot, dividend, discount and Black option price. |
| `python examples/native_mixed_portfolio.py` | Base; ordinary swap, bond and equity option prices. |
| `python examples/native_python_aad.py --numpy-only` | Base; independently compares the native multicurrency forward and sparse prepared forward economics. |
| `python examples/native_python_aad.py` | CPU Torch extra; frozen-model physical rates/FX NPV/CVA/DVA gradients, with independent forward assertions. |
| `python examples/native_exposure_sampling.py` | Base; 512-path budget, defensive importance sampling and pilot/ESS diagnostics; not default full-path exposure. |
| `python examples/native_mixed_bond_xva.py` | Base; 256 paths, scoped derivative XVA and uncollateralised holding-sleeve separation, same-grid assertions. |
| `python examples/native_mixed_financing_xva.py` | Base; shared-grid financing marks with independent static netting/PFE/CVA/DVA assertions; no general GMRA model. |
| `python examples/native_named_default_stress.py` | Base; two explicit physical FX stress cases, conditional loss not CVA or a default forecast. |
| `python examples/native_stress_domain.py` | Base; finite supplied physical stress candidates and reverse-stress result, not a global optimum. |
| `python examples/native_optional_bonds.py` | Base, expanded; bounded tree lattice callable/convertible pricing. |
| `python examples/native_convertible_bond.py` | Base, expanded convergence; 128/512/2048 steps, not a timing benchmark. |
| `python examples/native_nonlinear_stress.py` | Base, expanded; two supplied nonlinear stress candidates using bounded HW/G2 and convertible lattices. |
| `python -m examples.native_ten_currency_calibrated_book` | Base, expanded; included raw `tests/fixtures/ten_currency_curves/Input`, 41 contracts, 256 paths; synthetic LGM/credit parameters. |
| `python examples/ore_fixed_historical.py --help` | Base; CLI help smoke only. Actual replay requires the matching independently staged historical/ordinary XML pair and availability dates described in the [historical replay guide](../docs/ore-historical-fx-replay.md). |

Helper-only modules: `native_ten_currency_reset_book.py` (CCS composition),
`ten_currency_fixed_linear_source.py` and `ore_fixture_contracts.py` (raw
fixture construction), `notebook_incremental_graph.py` (matplotlib plotting)
and `notebook_stress_proxy_diagnostics.py` (NumPy/pandas diagnostics).
Their numerical uses are tested in the consuming examples and notebooks;
importing a helper alone is not a new pricing comparison.

## Bounded serial installed-wheel runner

From the candidate checkout, with the release wheel installed in a separate
environment containing its runtime dependencies, run:

```sh
python scripts/run_installed_examples.py --list
python scripts/run_installed_examples.py --python /path/to/wheel-env/bin/python \
  --expected-version 0.3.0 --expanded --aad --helpers
```

The default runs the core standalone examples; include `--expanded` for the
larger lattice and source fixture demonstrations, `--aad` for installed CPU
Torch and `--helpers` for helper imports (with plotting/test extras). For
`uv pip install --target` use `--site /path/to/isolated/target`. Add
`--historical /path/to/historical.xml --ordinary /path/to/ordinary.xml` for
the documented external input pair and historical window. For a single check use `--only pricing` (repeat `--only` for several).
No source data are downloaded by this runner.

Each example receives its own process, timeout and expected completion
witness; tests embedded in examples remain active. The source examples and
required repository data are copied to a scratch case, and the runner checks
the actual imported package origin and installed distribution version before
starting. Outputs and a JSON receipt (version, source commit, commands,
elapsed times, statuses, log files) remain outside the checkout. An unselected
optional lane is explicitly NOT_RUN, not passed. Numerical parity still
requires the independent source/comparison tests; neither stdout markers nor
elapsed seconds are a new benchmark claim.

See [package release checks](../docs/packaging.md#release-gate) and
[notebook execution](../notebooks/README.md#run-in-fresh-kernels).

See the [0.3.0 candidate example acceptance receipt](../docs/evidence/installed-examples-0.3.0.md)
for the dated full 22-check run, including the independently checked historical
window.
