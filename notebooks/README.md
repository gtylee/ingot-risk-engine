# INGOT notebook journey

Read **01 pricing → 02 market building → 06 sensitivity → 03 scenarios → 07 calibration and XVA → 11 CSA closeout**. Each step adds one market or valuation layer to an inspectable workflow.

| Notebook | Question and output | Evidence status |
|---|---|---|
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

```sh
RUN_DIR=$(mktemp -d /tmp/ingot-notebook-run.XXXXXX)
for name in 01_raw_ore_pricing 02_market_curves_and_optionlets 06_xml_sensitivity_and_streams 03_lgm_simulation 07_calibrated_eur_swap_xva 11_csa_margin_and_closeout; do
  env -u INGOT_NATIVE_ORACLE PYTHONPATH="$PWD/src" \
    python -m jupyter nbconvert \
    --to notebook --execute --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=240 --output-dir="$RUN_DIR" "notebooks/$name.ipynb" || exit 1
done
```

Run optional 04 and 05 the same way. Run 08/09 only when their source inputs are available; run 10 only when both roots are supplied. Lessons do not call native ORE, read `ExpectedOutput`, or use saved reports to produce prices.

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
