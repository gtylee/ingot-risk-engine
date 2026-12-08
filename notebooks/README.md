# INGOT notebook journey

Start with the two native, file-free lessons **12 typed quote curves and swap portfolio XVA/risk → 13 mixed portfolio pricing** if you already know Python and want to use INGOT directly. For the source-file and model-component route, read **01 pricing → 02 market building → 06 sensitivity → 03 scenarios → 07 calibration and XVA → 11 CSA closeout**. Each step adds one inspectable market or valuation layer.

| Notebook | Question and output | Evidence status |
|---|---|---|
| `12_native_swap_portfolio_xva_and_risk.ipynb` | How do typed deposit/swap quotes become a curve graph, a two-swap portfolio, common paths, netted exposure, CVA/DVA and 1bp raw-quote risk? | Synthetic native demonstration with cashflow, deflation, independent survival integration and bump-reprice checks. |
| `13_native_mixed_portfolio_pricing.ipynb` | How do fixed/FRN, callable, convertible and equity contracts reuse one typed market while retaining different result types? | Deterministic standalone reconciliation, independent Black formula and callable economics; convertible lattice convergence. Non-swap scenario/risk is explicitly rejected. |
| `01_raw_ore_pricing.ipynb` | How do raw ORE files become signed cashflows and NPV? Generated reports and PV reconciliation. | Deterministic pricing has bounded recorded/native evidence for specific cases. The notebook is a teaching walkthrough. |
| `02_market_curves_and_optionlets.ipynb` | How do selected quote roles build curves and optionlets? Dated discount, forward, and volatility plots. | Bounded curve and EUR cap/floor evidence; not every market configuration is accepted. |
| `06_xml_sensitivity_and_streams.ipynb` | What changes when selected raw quotes move? Rebuilt swap and FX values and one stress. | Implemented raw-quote diagnostic; par/build-node risks and the original mixed MarketRisk run remain unsupported. |
| `03_lgm_simulation.ipynb` | What do the simulated factor, conditional bond, and numeraire mean? | Component demonstration; no ORE pathwise or random-stream parity claim. |
| `07_calibrated_eur_swap_xva.ipynb` | How do raw quote fits, paths, closeout, credit, and funding connect? | One-trade diagnostic. Fit residuals are internal quote checks, not native parity. |
| `11_csa_margin_and_closeout.ipynb` | What is settled, pending, and frozen at default? Typed synthetic margin and MPOR ledgers. | Mechanics diagnostic; no integrated collateralized XVA or ORE report acceptance. |

## Optional extensions

`04_synthetic_exposure_xva.ipynb` explains exposure arithmetic using invented marks. `05_fx_model_clock_and_carry.ipynb` isolates FX orientation and deterministic carry. `08_raw_exposure_capfloor.ipynb` and `09_resettable_ccs_cashflows.ipynb` require a reviewed original `Examples/Exposure/Input` folder supplied with `INGOT_EXPOSURE_INPUT`. `10_minimalsetup_dual_clock_xva.ipynb` requires two reviewed MinimalSetup input roots in `INGOT_MINIMAL_SETUP_NATIVE_INPUT` and `INGOT_MINIMAL_SETUP_PYTHONORE_INPUT`; it is an advanced source-bound diagnostic. All optional cases consume raw files only.

## Run in fresh kernels

Requires Python 3.11+, INGOT from this checkout, QuantLib, NumPy, pandas, matplotlib, Jupyter, `nbformat`, and `nbclient`. The verified candidate environment was Python 3.14.6, QuantLib 1.44, NumPy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, nbformat 5.11.1, nbclient 0.11.0, and ipykernel 7.4.0. From the repository root, write executed results outside the source tree:

From the repository root, run the self-contained native and core lessons in fresh kernels. Executed results are written outside the source tree; kernel working directories are explicitly the repository root.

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
    "01_raw_ore_pricing", "02_market_curves_and_optionlets",
    "06_xml_sensitivity_and_streams", "03_lgm_simulation",
    "07_calibrated_eur_swap_xva", "11_csa_margin_and_closeout",
    "04_synthetic_exposure_xva", "05_fx_model_clock_and_carry",
]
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

The optional cases require the reviewed original raw input roots as described above. No notebook calls native ORE, reads ExpectedOutput, or uses saved reports to produce prices.

## Evidence labels

**Bounded native acceptance** means a dated native comparison for a specific source and analytic. **Implemented diagnostic** means the mechanics have focused tests or internal repricing checks, without implying ORE parity. **Open acceptance gate** means full source analytics, pathwise simulation, or report parity remains unestablished. In particular, the original multi-currency MinimalSetup simulation/XVA gate remains open even where aggregate outputs round similarly. Outputs saved in an older checkout are historical illustrations, not fresh validation evidence.


## Fresh execution recorded for this candidate

All 11 notebooks executed in separate clean kernels with no ORE executable and no `INGOT_NATIVE_ORACLE` setting. Total wall time was 30.1 seconds including kernel startup and the optional raw-source lessons; the six core lessons took 7.8 seconds. Optional 08–10 used the configured raw input directories above. These times are for this machine and environment, not a runtime guarantee. No test suite was run for this notebook-only change.

| Notebook | Wall time |
|---|---:|
| 01 raw pricing | 1.31 s |
| 02 markets and optionlets | 1.49 s |
| 06 raw quote sensitivity | 1.32 s |
| 03 LGM simulation | 1.32 s |
| 07 calibrated swap XVA | 1.51 s |
| 11 CSA closeout | 0.83 s |
| 04 synthetic exposure | 1.25 s |
| 05 FX clock and carry | 1.15 s |
| 08 raw cap/floor | 4.13 s |
| 09 resettable CCS | 5.08 s |
| 10 MinimalSetup diagnostic | 10.68 s |


## Release notebook check (8 December 2026)

The candidate's clean-kernel parallel baseline (four independent Python 3.14.6 kernels, QL 1.44 / NumPy 2.5.5) took 20.93s. After correcting the stale generic CCS source-FX field in 09, it passed in 6.33s. New 12 and 13 passed in 6.08s and 2.03s. Six independent native example scripts also ran successfully.

At this checkpoint, 01 and 02 remain blocked by a genuine ordinary EUR cap/floor market-snapshot issue: valid raw CAPFLOOR/RATE_NVOL quotes are omitted from the selected snapshot (only the two ZERO curve quotes remain), so stripping fails with "no selected normal cap/floor quotes for EUR-EURIBOR-6M/6M". No notebook has masked that issue or changed the raw fixture. The source fix and fresh rerun remain required before declaring the full 13-notebook suite green. The other 11 lessons executed successfully.

The new native swap portfolio reconciles to a £-82.83 deterministic NPV, independent EPE/CVA/DVA arithmetic and a £72.1612 one-basis-point projection quote delta. The mixed pricing portfolio totals £313,938.72; the issuer's call reduces the otherwise identical straight bond by £1,006.99, and its European equity call independently reconciles to £423.08589.
