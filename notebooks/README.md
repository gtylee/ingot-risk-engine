# INGOT notebook journey

After the [first swap example](../README.md#get-started), open
[12 · Swap portfolio XVA and quote risk](12_native_swap_portfolio_xva_and_risk.ipynb).
It follows two swaps from input quotes to signed cashflows, netted exposure
and credit adjustments. The sample data are included.

For the XML workflow, start with [01 · Pricing from raw ORE files](01_raw_ore_pricing.ipynb)
and continue to [02 · Market curves and optionlets](02_market_curves_and_optionlets.ipynb).
Use the table to choose a topic and check the evidence behind its outputs.
For current paired source XML/MPOR and replay, read the [CLI contract](../docs/ccs-paired-nolag-saved.md)
and [native golden evidence](../docs/paired-mpor-extended-golden.md); lesson 11
is a synthetic mechanics exercise, not that source route. Saved cell outputs
are historical teaching results, not a fresh release-wide notebook run.
[Kernel setup and execution](#run-in-fresh-kernels)

| Notebook | Business question and output | Measure and horizon | Evidence status |
|---|---|---|---|
| [12_native_swap_portfolio_xva_and_risk.ipynb](12_native_swap_portfolio_xva_and_risk.ipynb) | How do typed deposit/swap quotes become a curve graph, a two-swap portfolio, common paths, netted exposure, CVA/DVA and 1bp raw-quote risk? | Q-measure XVA paths; trade life and t0 raw-quote bumps | Synthetic native demonstration with cashflow, deflation, independent survival integration and bump-reprice checks. |
| [13_native_mixed_portfolio_pricing.ipynb](13_native_mixed_portfolio_pricing.ipynb) | How do fixed/FRN, callable, convertible and equity contracts reuse one typed market while retaining different result types? | Deterministic t0 pricing; contract maturity | Deterministic standalone reconciliation, independent Black formula and callable economics; convertible lattice convergence. Non-swap scenario/risk is explicitly rejected. |
| [14_native_cpu_aad_and_xva.ipynb](14_native_cpu_aad_and_xva.ipynb) | How do we differentiate a swap NPV, mixed-currency portfolio XVA and a physical model parameter? | Q-measure pathwise XVA; t0 price/market/model gradients | Synthetic, CPU float64 AAD; separate market/model risk, independent common-random-number bumps, explicit supported-scope limits. Requires optional Torch. |
| [15_exact_portfolio_compression.ipynb](15_exact_portfolio_compression.ipynb) | How can repeated swap cashflows share calculation work without changing legal netting or economic exposure? | Q-measure pathwise exposure; exact linear book life | Synthetic exact linear aggregation, uncompressed native repricing comparison and per-trade drilldown. Net-only/static credit scope; no active CSA, nonlinear products or compressed AAD claim. |
| [16_curve_and_volatility_calibration.ipynb](16_curve_and_volatility_calibration.ipynb) | How do quote conventions, overnight averaging/compounding, futures fixings, secondary curves, swaption premium clocks and cap/floor stripping affect calibration? | Risk-neutral t0 curve/option pricing; expiry and tenor grid | Synthetic typed calibration lessons, historical normal/Black swaption-grid diagnostic, explicit tenor-shifted Black pricing and a recorded native mixed-basket comparison (55 helpers, 1,442 checked coupons); per-quote premium receipts and started overnight caplets. No native ORE executable required by the notebook. |
| [22_calibrated_two_factor_lgm_xva.ipynb](22_calibrated_two_factor_lgm_xva.ipynb) | When do two rate factors improve swaption fit and exposure estimation, and when can one factor suffice? | Q-measure multi-date exposure; swaption expiry/tenor fit at t0 | Historical EUR quote and curve inputs; held-out tenors and exact nested-null equality. Requires SciPy. This two-factor research is separate from the source-grid one-factor parity gates. |
| [17_market_risk_and_adaptive_tail.ipynb](17_market_risk_and_adaptive_tail.ipynb) | How do physical rates/FX shocks become signed losses, weighted VaR/ES, adaptive exact repricing and importance-sampled tails? | P-measure physical shocks; scenario-horizon loss VaR/ES | Synthetic three-currency exact scalar/slab comparison, hard-interval toy, statistical fallback and likelihood-ratio-weighted Gaussian sampling at equal pricing budget. No ORE MarketRisk parity or estimated-bound certification. |
| [18_budgeted_pfe_sampling.ipynb](18_budgeted_pfe_sampling.ipynb) | How should a fixed exact-pricing budget estimate exposure tails and means? Part I samples equal-mass proxy strata; Part II uses defensive importance sampling and a known-mean digital call-spread control. | Synthetic option closeout at one observation/gap date; then uncollateralized domestic LGM exposure at three dates | Independent QuantLib full-pool comparison and measured stratified 100/250/500-price accuracy/cost; then matched 32-trial native studies of PFE, EPE and ES at 512 total valuations including the 128-path pilot. LGM PFE RMSE is 5.42% (MC), 4.43% (IS), 3.23% (IS + digital CV); EPE/ES use exact marks without the PFE control. Separate synthetic studies, not active CSA/MPOR or ORE nearest-rank parity. |
| [19_ten_currency_native_xva.ipynb](19_ten_currency_native_xva.ipynb) | Ten currencies, one future: source-selected curves, exposure, PFE, XVA, proxy-stratified tail sampling, active cash CSA/MPOR and funding. | Q-measure multi-date exposure/credit and funding | Two separate synthetic native 19-factor, 2,048-path experiments: 26-trade controlled book with independent QuantLib checks and stratified PFE, then a 41-trade source-calibrated mixed IRS/OIS/FX/resettable CCS book with explicit same-path unsecured/active collateral and funding, independent residual/credit checks, and an independent same-grid, fixed-model 19-trade native ORE reconciliation. The active 41-trade experiment is a separate native calculation, not full native ORE parity. |
| [20_incremental_analytics.ipynb](20_incremental_analytics.ipynb) | Can we amend one of 100 swaps without repricing the other 99, and change static credit without recomputing paths? | Deterministic t0 edits and Q-measure exposure/credit reuse | Executed native quote-built swap benchmark with exact fresh full-result comparisons, actual rebuild/reuse stage counts, sequential edit rollback, bounded cache and QuantLib runtime guard; a separate two-currency static-credit book compares every mark and profile. Includes the actual market dependency graph and selective same-grid block-backed marks; see the current [incremental-session contract](../docs/incremental-session.md). |
| [21_stress_search_and_conditional_default.ipynb](21_stress_search_and_conditional_default.ipynb) | How can a risk manager express scoped stress limits, search for losses in a fixed budget, and estimate loss if a named dealer defaults under specified market scenarios? | User-defined stress domain; t0 repricing and explicit named-default gap | Synthetic executed native pricing: scoped selectors, exact reverse stress, matched-budget direct/proxy policies for linear and nonlinear books, finer-lattice exact checks, signed conditional closeout and explicit reweighting. No global optimum, calibrated default law, contagion or ORE parity claim. |
| [01_raw_ore_pricing.ipynb](01_raw_ore_pricing.ipynb) | How do raw ORE files become signed cashflows and NPV? Generated reports and PV reconciliation. | Deterministic t0 cashflows/NPV | Deterministic pricing has bounded recorded/native evidence for specific cases. The notebook is a teaching walkthrough. |
| [02_market_curves_and_optionlets.ipynb](02_market_curves_and_optionlets.ipynb) | How do selected quote roles build curves and optionlets? Dated discount, forward, and volatility plots. | Risk-neutral t0 curves and volatility surface | Raw-source curve and EUR normal stripping walkthrough; lesson 16 demonstrates fuller typed premium, mixed-surface and started-caplet receipts. |
| [06_xml_sensitivity_and_streams.ipynb](06_xml_sensitivity_and_streams.ipynb) | What changes when selected raw quotes move? Rebuilt swap and FX values and one stress. | Deterministic t0 raw quote bumps | Raw-quote teaching diagnostic; separate source-bound MarketRisk implementations cover selected built-node and par risks. |
| [03_lgm_simulation.ipynb](03_lgm_simulation.ipynb) | What do the simulated factor, conditional bond, and numeraire mean? | Q-measure simulation through model dates | Component demonstration; no ORE pathwise or random-stream parity claim. |
| [04_synthetic_exposure_xva.ipynb](04_synthetic_exposure_xva.ipynb) | How do invented trade marks become netted exposure, deflation and credit adjustments? | Q-measure model numeraire over synthetic exposure dates | Synthetic arithmetic and model-numeraire diagnostic; no source-engine acceptance claim. |
| [05_fx_model_clock_and_carry.ipynb](05_fx_model_clock_and_carry.ipynb) | What currency orientation and time clock drive FX carry? | Q-measure future FX state and carry | Independent deterministic carry and random-path moment checks. |
| [07_calibrated_eur_swap_xva.ipynb](07_calibrated_eur_swap_xva.ipynb) | How do raw quote fits, paths, closeout, credit, and funding connect? | Q-measure model/exposure dates and static credit | One-trade constructed diagnostic; the independent mixed native calibration and ten-currency same-grid source gates are separate. |
| [08_raw_exposure_capfloor.ipynb](08_raw_exposure_capfloor.ipynb) | How do historical and projected cap/floor cashflows differ? | Deterministic t0 and coupon fixing/payment dates | Reviewed original Exposure raw input; separate mixed optionlet/IRS native XVA and started overnight caplet gates are linked. External raw input required. |
| [09_resettable_ccs_cashflows.ipynb](09_resettable_ccs_cashflows.ipynb) | How do FX resets change a cross-currency swap notional? | Deterministic t0 and contractual FX reset dates | Reviewed original Exposure raw input; independent forward/reset arithmetic. External raw input required. |
| [10_minimalsetup_dual_clock_xva.ipynb](10_minimalsetup_dual_clock_xva.ipynb) | Why can the scenario model and calibration use different clocks? | Q-measure model/calibration clocks over exposure dates | Historical dual-clock diagnostic; current same-grid source validation in lesson 19 is separate. This lesson requires external raw input roots. |
| [11_csa_margin_and_closeout.ipynb](11_csa_margin_and_closeout.ipynb) | What is settled, pending, and frozen at default? Typed synthetic margin and MPOR ledgers. | Synthetic closeout timeline; settlement and MPOR | Synthetic mechanics diagnostic; independently verified source-active CSA/MPOR cases are described in [current status](../docs/current-status.md). |

## Native calibration (lesson 16)

The single public `CalibrationRequest` takes named curve, cap/floor and swaption
surface recipes, LGM fit recipes and historical fixings. `calibrate_market`
resolves dependencies and returns inspectable calibration receipts. The lesson
covers OIS, average/subperiod coupons, futures, secondary curves and volatility
models with synthetic in-memory data, explicit tenor-shifted Black and a historical EUR ATM normal/Black quote-grid diagnostic. The independent [mixed native model basket](../docs/calibration-mixed-baskets.md) checks 55 swaption helpers and 1,442 unit-notional coupon records across five currencies. Continue with [lesson 22](22_calibrated_two_factor_lgm_xva.ipynb) to compare one- and two-factor calibration. It also shows why mixed-clock secondary
views remain inspectable even when they cannot be exported losslessly via
`to_market_inputs(curve_ids=...)`. Source XML workflows remain covered separately
in lessons 01, 02 and 07.

## Optional extensions

`04_synthetic_exposure_xva.ipynb` explains exposure arithmetic using invented marks. `05_fx_model_clock_and_carry.ipynb` isolates FX orientation and deterministic carry. `08_raw_exposure_capfloor.ipynb` and `09_resettable_ccs_cashflows.ipynb` require a reviewed original `Examples/Exposure/Input` folder supplied with `INGOT_EXPOSURE_INPUT`. `10_minimalsetup_dual_clock_xva.ipynb` requires two reviewed MinimalSetup input roots in `INGOT_MINIMAL_SETUP_NATIVE_INPUT` and `INGOT_MINIMAL_SETUP_PYTHONORE_INPUT`; it is an advanced source-bound diagnostic. All optional cases consume raw files only.

## Next: explicit AAD, compression, market risk, sampled PFE, incremental updates or stress

Lessons 01–13 teach the ordinary calculation and component contracts.
Lessons 14, 15, 17, 18, 20 and 21 explain the optional AAD, compressed net-only, physical market-risk, sampled-PFE, incremental session and stress APIs;
the same ideas also have separately runnable command-line examples:

- [Native float64 AAD](../examples/native_python_aad.py): install the
  optional `.[aad]` extra, or pass `--numpy-only` to demonstrate the common
  forward arithmetic without Torch. See [AAD scope and units](../docs/aad-architecture.md).
- [Compressed linear portfolio](../scripts/benchmark_super_swaps.py):
  start with `python scripts/benchmark_super_swaps.py --trades 100 --paths 32`
  from the repository root. See the [prepared request and net-only output
  contract](../docs/super-swap-compression.md). This is synthetic benchmark
  data, not an example of universal ORE-portability.
- [Exact and adaptive market risk](../docs/market-risk-tail.md): lesson 17
  separates P-measure shocks and empirical VaR/ES from Q-measure XVA.
  Lesson 17's executable book stays linear. The later exact flat-normal optionlet
  [matched benchmark](../docs/market-risk-tail.md#exact-normal-optionlet-slab-baseline)
  shows why batching is preferable to the historical AAD-informed proxy for that scope.
  Separate [bond lattice](../docs/market-risk-cached-bond-benchmarks.md) and
  [Bermudan GSR](../docs/market-risk-bermudan-proxy.md) studies test statistical
  selection for more expensive products; none certifies unpriced scenario losses.
  Lesson 17 also derives [Gaussian importance sampling](../docs/market-risk-importance-sampling.md)
  with raw likelihood ratios, independent pilot cost and equal-budget exact pricing.
  It does not require Torch.
- [Budgeted PFE sampling](../docs/proxy-stratified-pfe.md): lesson 18 Part I derives the
  stratified CDF, survival and finite-pool variance from a fixed nominal pool.
  Part II demonstrates a distinct likelihood-weighted importance sampler with a
  digital control on a typed LGM request. Neither method changes ordinary
  full-path analytics or P-measure VaR/ES; neither requires Torch.

- [Incremental analytics sessions](../docs/incremental-session.md): lesson 20 opens a typed versioned session, shows exact curve/trade reuse, static credit-only integration, source-compatible fallback and transactional guards. It does not require Torch.

- [Budgeted stress search](../docs/stress-search-policy.md): lesson 21 uses family, currency, tenor and pair selectors plus joint constraints; verifies exact direct/proxy candidate losses against source-bound native plans; compares callable/convertible lattice fidelity; and models named-default conditional closeout separately from market P&L and CVA. The source fixtures are in `examples/native_stress_domain.py`, `examples/native_nonlinear_stress.py` and `examples/native_named_default_stress.py`. No Torch needed.

Only lesson 10 requires its historical companion reference inputs; the
ordinary native Python and XML workflows do not require that old project.

## Notebook code style

Use explicit keyword arguments for INGOT constructors and function calls, including optional settings, to keep financial roles and conventions readable. Name arguments for other APIs wherever supported; positional-only or variadic operations (for example, QuantLib SWIG overloads, Python builtins and matplotlib's paired x/y plotting) retain the documented positional interface.

## Run in fresh kernels

From the checkout, install the kernel and plotting dependencies in the same
environment as INGOT. The notebook extra supplies the kernel. The following
command also installs the front end, execution tools, styled-table dependency
and SciPy (used in lesson 22):

```sh
uv sync --locked --extra test --extra notebook
. .venv/bin/activate
uv pip install jupyter nbformat nbclient jinja2 scipy
```

From the repository root, run the self-contained native and core lessons (including compression in 15, calibration in 16, market risk in 17, the combined sampled-PFE lesson in 18, ten-currency XVA in 19, incremental edits in 20, stress in 21 and calibrated two-factor rates in 22) in fresh kernels. Executed results are written outside the source tree; kernel working directories are explicitly the repository root. To include AAD lesson 14, add `--extra aad` to the sync command above and set `INGOT_NOTEBOOK_AAD=1` before running this command. Use a CPU-compatible Torch installation.

```sh
RUN_DIR=$(mktemp -d /tmp/ingot-notebook-run.XXXXXX)
export RUN_DIR
export PYTHONPATH="$PWD/src"
unset INGOT_NATIVE_ORACLE
python - <<'PYTHON'
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

root = Path.cwd()
output = Path(os.environ["RUN_DIR"])
names = [
    "12_native_swap_portfolio_xva_and_risk",
    "13_native_mixed_portfolio_pricing",
    "15_exact_portfolio_compression",
    "16_curve_and_volatility_calibration",
    "17_market_risk_and_adaptive_tail",
    "18_budgeted_pfe_sampling",
    "19_ten_currency_native_xva",
    "20_incremental_analytics",
    "21_stress_search_and_conditional_default",
    "22_calibrated_two_factor_lgm_xva",
    "01_raw_ore_pricing", "02_market_curves_and_optionlets",
    "06_xml_sensitivity_and_streams", "03_lgm_simulation",
    "04_synthetic_exposure_xva", "05_fx_model_clock_and_carry",
    "07_calibrated_eur_swap_xva", "11_csa_margin_and_closeout",
]
if os.environ.get("INGOT_NOTEBOOK_AAD") == "1":
    names += ["14_native_cpu_aad_and_xva"]
if os.environ.get("INGOT_EXPOSURE_INPUT"):
    names += ["08_raw_exposure_capfloor", "09_resettable_ccs_cashflows"]
if all(os.environ.get(key) for key in (
    "INGOT_MINIMAL_SETUP_NATIVE_INPUT", "INGOT_MINIMAL_SETUP_PYTHONORE_INPUT"
)):
    names += ["10_minimalsetup_dual_clock_xva"]
for name in names:
    path = root / "notebooks" / (name + ".ipynb")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=240, kernel_name="python3",
        resources={"metadata": {"path": str(root)}}).execute()
    nbformat.write(notebook, output / path.name)
    print("PASS", name)
PYTHON
```

Lesson 17 is included by default. Its independent ordinary scalar pricing deliberately starts
QuantLib coupon workers for 64 scenarios and can take around a minute; the prepared 10,000-row
comparison is much faster. Allow sufficient time for a fresh execution. The importance-sampling section runs a smaller live equal-budget experiment than the archived two-million-row benchmark. Lesson 18 performs a live 50,000-path independent QuantLib validation and a separate larger draw; archived results are used only for the accuracy and cost charts.
The expanded lesson 19 also runs a 41-trade source-calibrated active collateral/funding experiment on 2,048 paths and 412 event dates; allow around 20–30 seconds for that calculation and adequate memory for 34.6 million native marks. The notebook requires this repository's synthetic raw fixture, but no native ORE installation or oracle outputs. Lesson 20 deliberately performs three complete 100-swap native valuations to validate one incremental edit against an independent cold result; allow roughly two minutes or longer on a slower machine. Its smaller portfolio and credit sections run separately. Lesson 21 evaluates two 57-price nonlinear search policies and independent finer-lattice checks. Allow sufficient time for a fresh execution; observed timings depend on hardware and environment. The optional cases require the reviewed original raw input roots as described above. Lesson 22 needs SciPy and runs 32,768-path convergence. Lesson 18 Part II executes the shared native exposure API and compares three methods over 32 matched independent trials with two separate 65,536-path references; each trial has a total 512-valuation budget. The combined lesson also runs the separate Part I option-pool experiment. No notebook calls native ORE, reads ExpectedOutput, or uses saved reports to produce prices.

## Evidence labels

**Bounded native acceptance** means a dated native comparison for a specific source and analytic. **Implemented diagnostic** means the mechanics have focused tests or internal repricing checks, without implying ORE parity. **Open acceptance gate** means full source analytics, pathwise simulation, or report parity remains unestablished. MinimalSetup and the other selected originals have since been economically accepted in documented scopes; strict full-source report and stochastic parity is not implied. Outputs saved in an older checkout are historical illustrations, not fresh validation evidence. Keyword-only display edits do not refresh saved output or benchmark timings.


## Release 0.3.0 notebook execution (30 December 2026)

All **22 lessons / 226 code cells** executed successfully in separate fresh
Jupyter kernels against the exact detached source checkpoint
`a86bc95a0ac22bc4312657e555daa6a14ffcf748` (installed 0.3.0 wheel SHA-256
`3ea5c12c0c504bea3357bb9032f6dbbc9390d79382c533c98baad024226d9027`). The
sequential sum of measured kernel execution times was 238.048 s, not a
performance guarantee. Python 3.12.13 / QuantLib 1.44 / NumPy 2.5.5,
pandas 3.1.2 / matplotlib 3.11.2 / nbformat 5.11.1 / nbclient 0.11.0 /
ipykernel 7.4.0 / SciPy 1.18.1 / CPU Torch 2.15.0. Optional raw-input
lessons 08, 09 and 10 passed using committed input-only archives at ORE
`bf423b2bfe863914618ff8062a28c58038a0d0ab` and PythonORE
`e0a484590341c826da75c598647f74d0dd9004b2`; optional AAD lesson 14 and
SciPy two-factor lesson 22 also passed. No native oracle output was supplied.

That run exposed an output-hygiene issue: lesson 18 rewrote a tracked
historical benchmark JSON in the isolated checkout despite passing its
numerical assertions. The correction `cbea6f87d2cfb14930e55f84a39c9dcc0af5d23e`
changes only the notebook's export handling and a regression test, not the
engine. Lesson 18 alone was rerun at that exact checkpoint with a fresh kernel
(19/19 cells, 25.297 s; 0.3.0 wheel SHA-256
`9371aeca4fd0afe221aa1dc8ced60e88d82ac394af4ef03efa4febb6e9626b39`). Its
explicit scratch export contained 600 proxy and 960 native LGM replicate rows;
the historical JSON remained byte-identical (SHA-256
`62c77b28287739140a97f46de61aeb4eaccf40d4b6e655b035f79ba507f7ee6f`)
and the checkout remained clean. By default the live receipt now stays in
`tail_evidence`; set `INGOT_NOTEBOOK_ARTIFACT_DIR` to an explicit external
folder to export `pfe-tail-means-live.json`. The regression test checks default,
external, in-checkout and symlink destinations. Saved notebook display outputs
remain historical; this receipt is fresh execution evidence, not a new
end-to-end native ORE parity claim.


## Recorded execution evidence (historical clean kernels)

The historical clean-kernel environment included Python 3.14.6, QuantLib 1.44, NumPy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, nbformat 5.11.1, nbclient 0.11.0 and ipykernel 7.4.0. Later runs below identify their own versions.

At the historical release checkpoint `332aa2ec21a3574cf0cdbf0f3e6e7f0c5860256b`
(8 December 2026), all **13 notebooks passed** in independent fresh kernels
on the verified environment above, including optional raw-input lessons,
with four concurrent processes and 15.3 seconds total wall time. The earlier
selected cap/floor quote omission in 01 and 02 was fixed in source, not masked
in the notebooks. This is recorded execution evidence, not a claim that
every later checkpoint was rerun or a runtime guarantee.

The native swap lesson at its original release recorded a £−82.83 deterministic
NPV, independently checked exposure/CVA/DVA arithmetic and a £72.1612
one-basis-point projection quote delta. The mixed pricing lesson illustrates
the reduction in straight-bond value under an issuer call, independent
equity-call Black pricing, and convertible lattice convergence. These are
synthetic teaching examples; refer to [current status](../docs/current-status.md)
for native oracle comparisons.

The original lesson 17 was independently executed in a fresh Jupyter in-process kernel on
9 December 2026: 13 executable cells, four rendered charts, all numerical
assertions passed. On the six-trade synthetic book, the prepared 10,000-row
loop and typed slab calls took 1.0163 s and 0.0595 s respectively, with
matching losses and empirical 99%/99.9% VaR and ES. See the
[scope and evidence](../docs/market-risk-tail.md); timings are illustrative.

The expanded lesson 17 (importance sampling) was subsequently independently executed on 9 December 2026: 18 code cells and six charts, including a 200,000-scenario independent reference and a smaller live equal-price-budget exercise. Its executed cells and outputs were retained unchanged in the integrated notebook; the larger historical statistical experiment is documented separately.

Notebook 18 now includes the preserved PR26 EPE/ES study and its raw replicate receipt. All 19 Python cells were executed sequentially in a fresh Python 3.12.13 / QuantLib 1.44 process on 11 December 2026; assertions passed, and the [benchmark receipt](../docs/benchmark-results/pfe-tail-means-1210.json) was regenerated. This host has no offline Jupyter kernel or renderer, so the six stored rich outputs were retained from the earlier review run rather than re-rendered; the older stored figures came from Python 3.13 / QuantLib 1.38. The new EPE/ES receipt itself was regenerated under the required runtime. These are synthetic Python-engine studies, not native ORE acceptance claims.

Lesson 19 was first independently executed on 9 December 2026 (15 code cells, eight charts). The subsequent controlled 26-trade experiment contained 20 executed code cells and 14 charts, including the weighted proxy-stratification demonstration. All assertions passed. The synthetic CAD-reporting book has 26 trades, 19 factors, 21 exact event dates and 2,048 paths (1,118,208 marks). Native calculation took 0.473 s, excluding charts and independent validation. All 26 initial values agreed with independent QuantLib within CAD 3.5e-10; independently calculated exposure profiles agreed within CAD 5.11e-9, and CVA/DVA within CAD 4.55e-13. The separate zero-volatility calculation matched analytical marks within CAD 4.66e-10. Timing is illustrative; this is not a native ORE speed or general floating-index parity claim.

Lesson 20 was independently executed in a fresh Jupyter kernel on
9 December 2026 against reviewed incremental source checkpoint
8a748188660253f63b6d5e15835543dde9db1b8e: **20 executed code cells, three embedded
figures, all assertions passed**. The opening example shows the typed update
API and an actual market dependency graph: a 3M projection quote change
rebuilds just one of three curves and reprices one of two swaps. The complete
edited valuation matches a fresh run exactly. In the 100-swap book a fixed-rate
amendment took 0.422 s versus 31.528 s for a fresh valuation (74.7×), with
99 prices reused and zero curve bootstraps or schedule recompilations. The
no-op took 1.803 ms. Six smaller sequential edits matched fresh valuations.
A separate four-trade, 512-path two-currency static-credit update took
14.700 ms versus 51.431 ms fresh, with all marks, profiles and credit results
exact. A same-grid trade amendment took 31.65 ms, retaining three of four
mark owners, using block-backed raw storage, and matching a fresh run exactly.
An FX spot edit ran full fallback; invalid quotes, stale generations,
zero retention budget and calendar mutation were explicitly exercised.
Timing is illustrative, not a claim of general incremental XVA or ORE parity.

Lesson 21 was executed on 9 December 2026 in a fresh in-process Jupyter kernel
against the integrated stress source (17266de plus nonlinear policy bridge
5d885d0): **14 executed code cells, six embedded charts, all assertions passed**.
The native two-trade rates/FX case demonstrates seven active factors,
currency/tenor/pair selectors, a slope restriction, and a least-severe
observed USD 10k breach. At 57 exact valuations each, the linear direct and
proxy-guided searches found USD 122,325.91 and 132,451.32 losses. The five-trade,
14-factor nonlinear case found GBP 76,294.14 and 91,278.68 respectively in
approximately ten seconds per policy; finer trees changed those exact losses
by GBP 72.00 and 71.91. Both policies missed a separately supplied severe
candidate (GBP 101,136.80 loss), illustrating why this is search evidence,
not a global certificate. The named-default case reconciled signed net
closeouts and conditional losses independently and changed the conditional
mean from USD 7,320 to 10,980 under explicit reweighting.

Lesson 19's source-calibrated expansion was freshly executed on 9 December
2026 against source checkpoint `22a1e56`: **28 executed code cells, 18 charts,
all assertions passed**. The controlled 26-trade teaching experiment remains,
followed by a distinct 41-trade mixed book with 20 source-calibrated curves,
170 non-anchor pillars, nine same-day FX conversions, 2,048 paths, 412 exact
events and 34,594,816 marks. The live active-cash-CSA and funding calculation
took 20.60 seconds (excluding input construction, charts and independent
checks), with explicitly requested 99% PFE. Same-path unsecured/active CVA
were CAD 5,489.71/3,238.35; DVA CAD 4,245.36/205.11; FVA CAD 2,100.48.
Separate documented native ORE checks cover all 20 curves, 2,418 calibration
payment DFs, nine FX conversions and 29 original source NPVs, plus 134 signed
cashflows and identical external-market mark evidence on a separate
19-trade source book. Its separate 2,048-path fixed-model same-grid native comparison independently generates matching Sobol states and reconciles 389,120 trade marks, 40,960 net marks and CVA/DVA at native reporting precision. The augmented 41-trade active book uses
constructed raw quotes, illustrative frozen LGM parameters, static credit
and declared CSA/funding terms, not full stochastic or every-product ORE
parity. See [ten-currency oracle evidence](../docs/ten-currency-ore-oracle.md)
and [native collateral and funding](../docs/native-multicurrency-collateral.md).

Lesson 22 uses historical EUR quotes to compare one- and two-factor piecewise-volatility calibrations, a held-out tenor basket, same-book XVA convergence and a controlled nested one-factor null. The nested null is a model restriction; an exact quote fit alone does not imply the same exposure dynamics. Lesson 18 shows that the estimator should match the available paths: proxy stratification reweights a finite nominal pool, while importance sampling uses likelihood ratios for newly drawn paths. Its digital control applies to PFE only; EPE and ES are calculated from the same exact netted marks. Results are finite synthetic studies, not general variance-reduction guarantees. The [research receipt](../docs/pfe-option-controls-research.md) preserves earlier nonlinear option and frozen-VM gap ablations.
