# INGOT

**An independent Python pricing and risk engine for rates and FX, with an
ORE-compatible file interface and a native Python API.**

INGOT builds market curves, prices contractual cashflows, fits supported
LGM/FX models, simulates paths and calculates exposure, XVA and market risk.
It uses QuantLib for mature financial conventions and numerical primitives,
with typed Python contracts and vectorized valuation layers.

**Developer-stage software, not a production-certified ORE replacement.**
Eleven selected original ORE examples have economically accepted results
within their documented scopes. Product/market/analytic combinations, report
coverage, collateral, exercise and risk are not universally supported. Start
with the [capability and evidence matrix](docs/current-status.md) for the
exact boundaries.

## Get started

Python 3.11+ is required. Install from this repository checkout:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

A native ORE executable is not required to calculate with INGOT.

### Native Python: no XML required

The ordinary public entry point is `ingot.run(AnalyticsRequest(...))`.
Supply typed trades, market inputs, valuation date and explicit curve roles;
receive typed prices, cashflows and supported requested analytics.

```sh
python examples/native_python_pricing.py
python examples/native_python_xva.py
python examples/native_mixed_portfolio.py
```

These runnable, synthetic examples demonstrate two-curve swap pricing,
quote bootstrap and static bilateral swap XVA/risk, and deterministic mixed
bond/equity pricing. See the [native API guide](docs/native-python-api.md)
and [notebook journey](notebooks/README.md) for step-by-step explanations.

### ORE XML: existing file layout

Run from the case directory containing `Input/`. For a small, included
raw-quote fixture, use a scratch copy:

```sh
CASE=$(mktemp -d)
cp -R tests/fixtures/minimal_eur_swap/Input "$CASE/"
(cd "$CASE" && ingot Input/ore.xml)
ls "$CASE/Output"
```

Read `Output/npv.csv` and `Output/flows.csv`. For your own supported source
case use `ingot Input/ore.xml` or `python -m ingot Input/ore.xml`, preserving
relative dependencies and configured output paths.

On supported CCS-containing swap books, source XML can request in-memory
simulation and XVA without multi-gigabyte cube dumps. See the
[lean report controls](docs/cli-compatibility.md#lean-ccs-containing-swap-reports).

Exit status **0** means the supported requested outputs completed. Exit **255**
means rejection or incomplete coverage; some bounded source routes publish
only computed reports with an explicit manifest. Inspect the receipt rather
than assuming the presence of a CSV proves completeness. See
[CLI compatibility](docs/cli-compatibility.md).

## Optional computation layers

These are explicit choices, not changes to the ordinary default route.

| I want to… | Interface and boundary |
| --- | --- |
| Calculate PyTorch/AAD derivatives | Install the `aad` extra. Use the [typed AAD APIs](docs/aad-architecture.md) for the represented NPV, frozen-model XVA, curve-quote and model-risk chains. Separate frozen collateral/exercise and source CCS graph components exist; no unified XML calibration/CSA/exercise AAD engine. |
| Use CPU Torch on ORE XML | `ingot Input/ore.xml --scenario-backend torch-cpu` selects forward conditional pricing for eligible CCS-containing swaps with inactive CSA; it is not full-workflow AAD. |
| Value a large linear netted book | `prepare_compressed_portfolio` resolves reusable, auditable contractual cashflow coefficients; `ingot.run(CompressedAnalyticsRequest(...))` selects market/model/scenarios/credit/backend separately. [Compressed portfolio API](docs/super-swap-compression.md): local term IRS and deliverable FX forwards, native multicurrency LGM/static credit, net-only float64 economic exposure, with original-trade drilldown. Not per-trade ORE float32 cube/report equality. |

```sh
# Real CPU Torch and the native rates/FX AAD demonstration
python -m pip install -e '.[aad]'
python examples/native_python_aad.py
# The same example's NumPy forward calculation works without Torch
python examples/native_python_aad.py --numpy-only
```

The default installation and ordinary import do not load Torch.

## Measured performance

These are separate, precisely scoped local measurements on an Apple Silicon
CPU, not a universal speed ratio:

| Workload | Observed result |
| --- | --- |
| 84 swaps, five currencies, 2,048 paths, 243 dates; full CLI reports | **70.69 → 35.10 s** after report optimization. All 109 files byte-identical (2.425 GB). |
| Same ordinary uncompressed book, lean NPV/XVA/exposure output | **12.97 s**, 1.69 MB of reports, retained financial bytes identical to the full calculation. Different output workload, same valuation. |
| 100,000 synthetic linear trades, five legal nets, 2,048 paths, 243 dates; compressed native net-only execution | **4.48 s** compile plus evaluation, 0.56 GiB peak RSS; repeated contractual shapes allow extensive compression. Synthetic request construction is separate; no uncompressed 100k baseline or per-trade report claim. |

See [matched calculation and report benchmarks](docs/performance.md),
[compression evidence and reduced-sharing stress](docs/super-swap-compression.md)
and [AAD performance with explicit derivative scope](docs/aad-multicurrency-performance.md).

## Where to go next

| Goal | Start here |
| --- | --- |
| Check supported products and remaining limits | [Current status](docs/current-status.md) |
| Learn the valuation flow | [Notebook journey](notebooks/README.md), [developer walkthrough](docs/developer-walkthrough.md) |
| Understand layers and source/model ownership | [Architecture](docs/architecture.md), [folder rules](AGENTS.md) |
| Reproduce evidence or extend the engine | [Validation guide](docs/validation-infrastructure.md), [test setup](docs/parallel-unit-tests.md) |
| Find detailed mathematical and source notes | [Documentation index](docs/README.md) |

## Validate changes

Install the test extra and stage the pinned public ORE raw-source fixtures
as described in the [portable test setup](docs/parallel-unit-tests.md):

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests/unit/sensitivity/test_repricing.py
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-run tests/unit
python scripts/architecture/check_architecture.py
```

Use a new output directory for the parallel runner. The optional CPU-Torch
CI job covers numerical derivatives, source XML, compression and the native
example; ordinary validation does not install Torch. Independent native ORE
comparisons are opt-in and run with a separately supplied executable; see
[validation guide](docs/validation-infrastructure.md). Reference outputs are
never supplied to INGOT as pricing inputs.

Validate your own source/model/product combinations independently before
relying on this engine in any risk or production workflow.
