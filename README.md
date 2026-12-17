# INGOT

**An independent Python pricing and risk engine for rates and FX, with an
ORE-compatible file interface and a native Python API.**

INGOT builds market curves, prices contractual cashflows, fits supported
LGM/FX models, simulates paths and calculates exposure, XVA and market risk.
It uses QuantLib for mature financial conventions and numerical primitives,
with typed Python contracts and vectorized valuation layers.

## Three big ideas

- **Vectorized multicurrency XVA.** 84 swaps across five currencies, 2,048
  Monte Carlo paths and 243 dates: **13.40 seconds versus 252.59 seconds
  for native ORE (18.85×)**, with all 89 XVA report rows byte-identical.
- **Exact portfolio compression.** Compile repeated contractual cashflows
  into reusable netting-set coefficients, then value the compressed book
  directly. **100,000 linear trades, five legal netting sets, 2,048 paths
  and 243 dates in 4.48 seconds**, including compression, at 0.56 GiB peak RSS.
  This is net-only economic exposure, not a 100,000-trade cube; original-trade
  drilldown remains available.
- **PyTorch AAD.** Differentiate NPV, CVA and DVA through the vectorized
  valuation graph instead of bumping every factor and rerunning the book.
  **72.6× faster than conventional INGOT bumps** for 22 market factors
  and three objectives on a 100-trade, 1,024-path book (1.11 s versus
  80.79 s), with independent numerical reconciliation.

These are measured results on the specified workloads, not universal
speedups. See [performance](#measured-performance),
[compression](docs/super-swap-compression.md) and
[AAD architecture](docs/aad-architecture.md) for the exact financial and
derivative scopes.

**Developer-stage software, not a production-certified ORE replacement.**
Eleven selected original ORE examples have historical, economically accepted
results within their documented scopes. Product/market/analytic combinations,
report coverage, collateral, exercise and risk are not universally supported.
Start with the [capability and evidence matrix](docs/current-status.md) for the
current source boundaries and dated native comparisons.

## Get started

Python 3.11+ and QuantLib-Python 1.44+ are required. The source cap/floor
helper construction uses the binding that sets an effective date and excludes
the first caplet; that helper is unavailable in QuantLib-Python 1.38. The
public factory does not expose the same two-argument operation, so a fallback
would change the helper schedule. Install from this repository checkout:

```sh
uv sync --locked
```

For tests or notebooks, add the corresponding locked extra (for example,
`uv sync --locked --extra test --extra notebook`). See the
[packaging guide](docs/packaging.md) for the optional CPU AAD environment and
wheel/sdist checks.

For wheel/sdist builds, compatibility details, and release smoke checks, see
the [packaging guide](docs/packaging.md).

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

Exit status **0** means the route completed its requested calculation, or,
for original-report routes, that the requested core analytics completed even
if supplemental reports remain incomplete. Exit **255** means rejection or
incomplete core coverage (or incomplete coverage on other routes); some
bounded source routes still publish computed reports. For original-report
routes, inspect `ingot_original_report_manifest.json`:
`core_analytics_complete` is not the same as overall `complete`. Check each
artifact status before consuming a report. See
[CLI compatibility](docs/cli-compatibility.md#interpreting-completion).

## Pricing and risk technologies

Compression and AAD are first-class INGOT capabilities. Select the execution
route that fits the financial question: ordinary exact pricing, compressed
netted valuation, differentiable pricing, or physical scenario risk. The
standard route remains deliberately available as an independent reference.

| I want to… | Interface and boundary |
| --- | --- |
| Calculate PyTorch/AAD derivatives | Install the `aad` extra. Use the [typed AAD APIs](docs/aad-architecture.md) for the represented NPV, frozen-model XVA, curve-quote and model-risk chains. Separate frozen collateral/exercise and source CCS graph components exist; no unified XML calibration/CSA/exercise AAD engine. |
| Use CPU Torch on ORE XML | `ingot Input/ore.xml --scenario-backend torch-cpu` selects forward conditional pricing for eligible CCS-containing swaps with inactive CSA; it is not full-workflow AAD. |
| Compute weighted physical market VaR/ES | `MarketShockBatch`, `run_exact_market_risk`, and `prepare_batched_exact` / `run_batched_market_risk` for local fixed/term-index IRS, direct-reporting deliverable FX and explicit flat-normal caps/floors on dated built zero nodes. Adaptive rank refinement requires real hard loss bounds for conditional certification or full weighted exact fallback; learned proxy intervals are not certified. [Scope and benchmarks](docs/market-risk-tail.md). |
| Spend a physical market-risk pricing budget on rare losses | Explicit [defensive Gaussian importance sampling](docs/market-risk-importance-sampling.md) uses the same P-measure target and exact pricer, with likelihood-ratio weights and an independent directional pilot. Statistical accuracy requires fresh model/portfolio validation. |
| Estimate EPE, ENE, PFE, CVA and DVA from one simulation | `ExposureRequest` separates sampling (`NominalMonteCarlo` or `DefensiveImportanceSampling`) from measures (`EPE`, `ENE`, `PFE` with `DigitalCV`, `CVA`, `DVA`). Shared exact marks and likelihood weights; pilot counts towards the total budget. [Notebook 18](notebooks/18_budgeted_pfe_sampling.ipynb) demonstrates uncollateralized single-currency LGM swaps and independent static credit; its ES calculations are derived separately from the sampled marks, not requested as an API measure. |
| Estimate a future exposure quantile using sampled exact paths | Optional [proxy-stratified PFE](docs/proxy-stratified-pfe.md) for one equal-mass nominal path population, netting set and fixed exposure/closeout event; weighted left quantile, not the default ORE nearest rank. |
| Value a large linear netted book | `prepare_compressed_portfolio` resolves reusable, auditable contractual cashflow coefficients; `ingot.run(CompressedAnalyticsRequest(...))` selects market/model/scenarios/credit/backend separately. [Compressed portfolio API](docs/super-swap-compression.md): local term IRS and deliverable FX forwards, native multicurrency LGM/static credit, net-only float64 economic exposure, with original-trade drilldown. Not per-trade ORE float32 cube/report equality. |

```sh
# Real CPU Torch and the native rates/FX AAD demonstration
uv sync --locked --extra aad
python examples/native_python_aad.py
# The same example's NumPy forward calculation works without Torch
python examples/native_python_aad.py --numpy-only
```

The default installation and ordinary import do not load Torch.

For deterministic physical (P) market-risk scenarios, the [market-risk guide](docs/market-risk-tail.md)
and [notebook 17](notebooks/17_market_risk_and_adaptive_tail.ipynb) demonstrate exact scenario values,
weighted VaR/ES, adaptive tail selection and defensive Gaussian importance sampling, distinct from XVA and ORE MarketRisk sensitivity reports.
Use exact batching first: the matched-source 10,000-scenario IRS/FX/normal cap/floor book took 0.078 s
including both 99% and 99.9% risk reductions. The corresponding historical surrogate is slower than exact.
Separate [callable/convertible](docs/market-risk-cached-bond-benchmarks.md) and
[Bermudan swaption](docs/market-risk-bermudan-proxy.md) research explores selective pricing for costly
lattices/integration engines. A fresh 10k Bermudan sample recovered both empirical tails with 4% exact pricing
(26× warm, 11× including fit), but smaller budgets and a shifted-regime sample failed the preset tolerance.
Learned loss envelopes are statistical, not certified bounds; require explicit exact fallback.

Two separate sampling experiments spend a limited exact pricing budget more effectively. On a synthetic
six-trade P-measure book, [importance sampling](docs/market-risk-importance-sampling.md) reduced 99.9% VaR
RMSE from 4.44% to 0.37% at 4,097 total exact PVs including the pilot. For an idealized option closeout,
[proxy-stratified PFE](docs/proxy-stratified-pfe.md) reduced fixed-pool 99% PFE RMSE from 15.02% to 0.83%
at 250 exact paths (1.75% against a separate larger population). The integrated importance-sampling and digital-control experiment in [notebook 18](notebooks/18_budgeted_pfe_sampling.ipynb) reduces 99% PFE RMSE from 5.42% (nominal MC) to 4.43% (IS) to 3.23% (IS + digital CV) at 512 total valuations including pilot, across 32 independent trials. These are statistical experiments, not native ORE parity or universal performance guarantees; ordinary full-path analytics remain unchanged.

## Measured performance

### Native ORE versus INGOT: matched lean CLI

Fresh sequential runs on the same Apple Silicon machine, with 84 swaps
(60 IRS and 24 CCS), five currencies, five inactive-CSA netting sets,
243 dates including t0, and identical raw XML and seeded Monte Carlo inputs.
Both engines calculate NPV, exposure and CVA and publish their lean reports;
cube dumps and cashflow/additional-result reports are disabled.

| Monte Carlo paths | Native ORE | INGOT | Wall-time ratio | XVA agreement |
| ---: | ---: | ---: | ---: | --- |
| 128 | 16.13 s | 9.09 s | 1.78× | All 89 rows byte-identical |
| 1,024 | 120.14 s | 10.46 s | 11.48× | All 89 rows byte-identical |
| 2,048 | 252.59 s | 13.40 s | **18.85×** | All 89 rows byte-identical |

These are single measured runs, not general speed claims. Native ORE writes
additional auxiliary reports (about 6.60 MB versus INGOT's 1.69 MB), so the
same requested financial scope is not an identical output-byte workload.
This comparison does not establish strict pathwise parity.

**Native ORE scale extrapolation (not measured):** assuming wall time is
proportional to paths beyond the 2,048-path point, the same 84-swap book
would take about **8.4 minutes at 4,096 paths** or **16.8 minutes at 8,192
paths**. Assuming instead proportional scaling with trade count, 1,000
similarly structured swaps at 2,048 paths would be roughly **50 minutes**.
Both are simple projections, not a benchmark of ORE's optimized large-book
or multithreaded execution.

### Exact compression and PyTorch AAD: measured at scale

| Workload and scope | Measured result |
| --- | --- |
| 100 synthetic IRS/FX forwards, 1,024 paths, 58 dates; all 22 physical market axes, three objectives (NPV/CVA/DVA), frozen model | Native INGOT bump-and-reprice **80.79 s** vs CPU Torch AAD **1.11 s** (72.6×), independently reconciled. |
| 1,000 synthetic IRS/FX forwards, five currencies, 2,048 paths, 243 dates; frozen-model NPV/CVA/DVA | Forward-only **11.28 s**, all 66 derivatives **35.35 s** including preparation. No full cube, PFE, active CSA or ORE XML AAD claim. |
| 100,000 synthetic linear trades, five legal nets, 2,048 paths, 243 dates | **4.48 s** exact net-only compression compile plus evaluation, 0.56 GiB peak RSS. Repeated contractual shapes; no per-trade cube or uncompressed 100k baseline. |

**Illustrative sensitivity extrapolation (not a measured ORE risk run):**
a naive central-difference calculation with a base run and two independent
full calculations per factor would require 45 runs for 22 factors. Applying
the 2,048-path CLI times above gives about **3.16 hours for ORE vs 10.05
minutes for INGOT** without reuse or parallelism. The separate 1,000-trade
AAD experiment required about 3.14× its own forward time; applying that
ratio illustratively to the 13.40-second INGOT CLI gives about **42 seconds**.
The 84-swap CCS portfolio is not a validated end-to-end AAD workload and this
42-second figure is not a forecast or a measured apples-to-apples speedup.
Native ORE also implements computation-graph AAD (see its upstream
`Examples/Performance/ore_cvasensi.ipynb`); this is not a comparison
against ORE AAD or its optimized sensitivity engine. The comparison is
explicitly a naive serial full-rerun scenario.

See [matched calculation and report benchmarks](docs/performance.md),
[compression evidence and reduced-sharing stress](docs/super-swap-compression.md)
and [AAD performance with explicit derivative scope](docs/aad-multicurrency-performance.md).

## Where to go next

| Goal | Start here |
| --- | --- |
| Check supported products and remaining limits | [Current status](docs/current-status.md) |
| Learn the valuation flow | [Notebook journey](notebooks/README.md), [developer walkthrough](docs/developer-walkthrough.md) |
| Calculate physical scenario VaR and ES | [Exact/adaptive market risk guide](docs/market-risk-tail.md), [importance sampling](docs/market-risk-importance-sampling.md), [notebook 17](notebooks/17_market_risk_and_adaptive_tail.ipynb) |
| Explore proxy-stratified exposure/PFE | [Estimator and evidence](docs/proxy-stratified-pfe.md), [notebook 18](notebooks/18_budgeted_pfe_sampling.ipynb) |
| Understand layers and source/model ownership | [Architecture](docs/architecture.md), [folder rules](AGENTS.md) |
| Reproduce evidence or extend the engine | [Validation guide](docs/validation-infrastructure.md), [test setup](docs/parallel-unit-tests.md) |
| Find detailed mathematical and source notes | [Documentation index](docs/README.md) |

## Validate changes

Install the test extra and stage the pinned public ORE raw-source fixtures
as described in the [portable test setup](docs/parallel-unit-tests.md):

```sh
uv sync --locked --extra test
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

## Licence

Ingot’s original code is released under [BSD 3-Clause](LICENSE). Third-party material retains its own terms; see [Third-party notices](THIRD_PARTY_NOTICES.md).
