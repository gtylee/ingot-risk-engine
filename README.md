# INGOT

**An independent Python pricing and risk engine for rates and FX, with an
ORE-compatible file interface and a native Python API.**

Build market curves, value contractual cashflows, calibrate and simulate
LGM/FX factors, and calculate exposure, XVA and market risk for implemented
source configurations. INGOT uses QuantLib for mature financial conventions
and numerical primitives; its own typed, vectorized valuation and scenario
layers do not require the native ORE executable.

The eleven selected original ORE examples have economically accepted results
**within their documented scopes**. That is not complete ORE compatibility,
all report flags, byte-identical stochastic parity, or production sign-off.
See [current capability and verification status](docs/current-status.md) for
what has been checked, what is partial, and what remains unsupported.

## Get started

Python 3.11+ is required. From a local checkout:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Install **this checkout**, not the unrelated PyPI package named `ingot`.
No native ORE executable is required to calculate with INGOT.

### 1. Native Python: no XML files required

The public interface is `ingot.run(AnalyticsRequest(...)) -> AnalyticsResult`.
Supply a valuation date, typed contracts, market inputs and explicit curve
bindings. Receive typed prices, cashflows and any supported requested analytics.

```sh
python examples/native_python_pricing.py
python examples/native_python_xva.py
python examples/native_mixed_portfolio.py
```

The first script prices a swap with two independently selected curves; the
second demonstrates quote-based curve building, seeded LGM paths, bilateral
netting, static CVA/DVA and bump-and-reprice NPV risk. The third prices a
mixed swap/bond/equity portfolio without inventing unsupported analytics.
Inputs are illustrative, not live market data.

Read the [native API guide](docs/native-python-api.md) for exact request
restrictions and the [notebook journey](notebooks/README.md) for runnable,
step-by-step explanations with intermediate results.

### Optional: native PyTorch and AAD

The ordinary install and default `run` route do not require Torch. Install
the optional extra to differentiate the supported typed native sources:

```sh
python -m pip install -e '.[aad,test]'
python examples/native_python_aad.py
# Without Torch, the same constructed example validates NumPy forward economics:
python examples/native_python_aad.py --numpy-only
```

The opt-in APIs include scoped deterministic NPV and calibration-quote
adjoints, and frozen-model multicurrency local term-swap/deliverable FX
forward NPV/CVA/DVA adjoints. Separately prepared APIs extend these with
stochastic curve-quote risk, model-parameter risk and resolved model-volatility
basket projections, source-bound CCS parallel curve/FX spot risk, and frozen
collateral/MPOR or exercise cashflow policies. These are scoped derivatives,
not a general combined XVA recalibration engine.

For eligible ORE XML CCS-containing portfolios with inactive CSA, select
CPU Torch **forward-only** scenario pricing explicitly:

```sh
ingot Input/ore.xml --scenario-backend torch-cpu
```

The default remains NumPy; the option fails closed for unsupported source
configurations. It does not differentiate the XML workflow. Read the
[AAD API and scope](docs/aad-architecture.md), [multicurrency example and
semantics](docs/aad-multicurrency-lgm.md), [source CCS
risk](docs/aad-ore-frozen-source-ccs.md), [collateral and exercise
policies](docs/aad-collateral-mpor.md) and [measured
performance](docs/aad-multicurrency-performance.md).

### Optional: compressed net-only linear portfolios

Prepare an immutable `CompressedPortfolio` once from the original trades,
contract conventions, selected curve roles and historical fixings. Then run
a separate `CompressedAnalyticsRequest` through `ingot.run`, supplying the
actual dated market, model, scenarios, static credit, FX spots and backend.
The supported local term IRS/deliverable FX forward scope preserves legal
netting and original event geometry, and computes global net profiles/XVA
without materializing a full per-trade scenario cube. This is float64
economic net exposure, not native ORE float32 per-trade report parity or a
general compression of optional/nonlinear or collateralized products.
[Compressed portfolio API and measured evidence](docs/super-swap-compression.md).

### 2. ORE XML: use the existing file layout

Run from the case directory containing `Input/`, keeping source inputs and
calculated outputs separate. Try the small included raw fixture in a scratch
case so the checked-in inputs remain untouched:

```sh
CASE=$(mktemp -d)
cp -R tests/fixtures/minimal_eur_swap/Input "$CASE/"
(cd "$CASE" && ingot Input/ore.xml)
ls "$CASE/Output"
```

`Output/npv.csv` and `Output/flows.csv` contain the requested price and signed
cashflow rows. For your own ORE case, invoke `ingot Input/ore.xml` (or
`python -m ingot Input/ore.xml`). Keep the source's relative dependency paths
and configured output directory intact.

INGOT exits **0** for a completed supported request and **255** on a rejected
or incomplete request. Some source-specific routes deliberately publish
verified partial files with an explicit coverage/generation manifest; check
`ingot_original_report_manifest.json` where provided, rather than treating
files alone as evidence of completion. MinimalSetup has a separate
`ingot_compatibility_xva.json` receipt. Missing or unsupported economics
are never interpreted as zero. See [CLI compatibility](docs/cli-compatibility.md).

## What to read next

| I want to... | Start here |
| --- | --- |
| Understand supported products and limitations | [Current status](docs/current-status.md) |
| Use INGOT in Python | [Native API](docs/native-python-api.md), [examples/](examples/) |
| Learn the valuation flow | [Notebooks](notebooks/README.md), [developer walkthrough](docs/developer-walkthrough.md) |
| Extend the engine without crossing layers | [Architecture](docs/architecture.md), [folder ownership rules](AGENTS.md) |
| Reproduce numeric evidence | [Validation guide](docs/validation-infrastructure.md), [test suites](docs/parallel-unit-tests.md) |
| Understand performance | [Matched portfolio benchmarks](docs/performance.md) |
| Use optional tensor/AAD risk | [AAD architecture and APIs](docs/aad-architecture.md), [multicurrency performance](docs/aad-multicurrency-performance.md) |
| Find detailed mathematical and source notes | [Documentation index](docs/README.md) |

## Validate changes

Run the focused or parallel unit suite from the repository root:

```sh
python -m pytest -q tests/unit/sensitivity/test_repricing.py
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-run tests/unit
python scripts/architecture/check_architecture.py
```

The separate CPU-Torch CI job runs the focused numerical regression,
pinned raw-source XML forward checks and optional native AAD example. The default CI jobs remain no-Torch. To
exercise the same optional gate locally, install the `aad` extra and run
`python -m pytest -q tests/unit/numerical tests/unit/domain/test_valuation_ir.py`.

Use a new output directory for the parallel runner. Native comparisons are
opt-in and use an independent ORE executable as an external oracle:

```sh
INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_oracle.py
```

The native comparison stages independent input-only copies, then compares
explicit schemas, row identities, numeric tolerances and source hashes.
No native reference result is supplied to INGOT. The unit suite is not a
native-oracle comparison; see the [evidence labels](docs/current-status.md#how-to-read-evidence).

INGOT is a developer-stage engine. Validate your own product and market
configurations against an independent reference before relying on them in
risk or production workflows. [Known limits](docs/current-status.md#not-yet-a-general-ore-replacement).
