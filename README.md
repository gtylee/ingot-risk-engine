# INGOT

**An independent Python pricing and risk engine for rates and FX, with an
ORE-compatible file interface and a native Python API.**

Build market curves, value contractual cashflows, calibrate and simulate
LGM/FX factors, and calculate exposure, XVA and market risk for implemented
source configurations. INGOT uses QuantLib for mature financial conventions
and numerical primitives; its own typed, vectorized valuation and scenario
layers are independent of both ORE and PythonORE.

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
| Find detailed mathematical and source notes | [Documentation index](docs/README.md) |

## Validate changes

Run the focused or parallel unit suite from the repository root:

```sh
python -m pytest -q tests/unit/sensitivity/test_repricing.py
python scripts/run_unit_tests_parallel.py --workers 24 --output-dir /tmp/ingot-unit-run tests/unit
python scripts/architecture/check_architecture.py
```

Use a new output directory for the parallel runner. Native comparisons are
opt-in and use an independent ORE executable as an external oracle. For the
three-engine comparison script, supply an independent PythonORE checkout and
interpreter as well:

```sh
python scripts/compare_native.py \
  --fixture tests/fixtures/minimal_eur_swap \
  --native-ore /path/to/ORE \
  --pythonore-root /path/to/PythonOreRunner \
  --pythonore-python /path/to/pythonore-venv/bin/python \
  --provenance-output /tmp/ingot-native-comparison.json
```

The comparator stages independent input-only copies, completes both runs,
then compares explicit schemas, row identities, numeric tolerances and source
hashes. No native reference result is supplied to INGOT. The unit suite is
not a native-oracle comparison; see the [evidence labels](docs/current-status.md#how-to-read-evidence).

INGOT is a developer-stage engine. Validate your own product and market
configurations against an independent reference before relying on them in
risk or production workflows. [Known limits](docs/current-status.md#not-yet-a-general-ore-replacement).
