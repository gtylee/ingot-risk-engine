# INGOT documentation

## Start here

[0.3.0 release notes and scope](release-0.3.0.md) · [Historical evidence by revision](current-status.md)

| Goal | Guide |
| --- | --- |
| Install INGOT and price a first swap | [First run](../README.md#get-started) · [Release artifacts and optional dependencies](packaging.md) |
| Price a portfolio or run an XML case | [Native Python API](native-python-api.md) · [XML CLI and report completion](cli-compatibility.md) |
| Work through an example | [Standalone example inventory and installed-wheel runner](../examples/README.md) · [Notebook guide](../notebooks/README.md) |
| Check what has matched native ORE | [Capability matrix, evidence labels and limitations](current-status.md) |
| Understand or change the engine | [Developer walkthrough](developer-walkthrough.md) · [Architecture](architecture.md) · [Folder ownership](../AGENTS.md) |
| Check correctness or speed | [Independent validation](validation-infrastructure.md) · [Tests](parallel-unit-tests.md) · [Architecture gate](architecture-gates.md) · [Performance measurements](performance.md) |

The topic notes below include dated checkpoints. Read each comparison with its
inputs, requested reports and tolerances. [Source fixture attribution](third-party/README.md)

## Optional tensor and adjoint risk

The ordinary native/ORE routes remain independent of Torch. These are
scoped, separately selected APIs, with opt-in CPU Torch forward pricing
for eligible CCS-containing ORE XML books, not a blanket change to the
default analytics dispatcher. Start at the runnable
[typed native AAD example](../examples/native_python_aad.py).

- [Backend, deterministic product and calibration adjoints](aad-architecture.md)
- [Sparse CPU forward evaluator](aad-sparse-cpu-forward.md)
- [Bounded sparse path objective adjoints](aad-sparse-cpu-adjoint.md)
- [Two-currency baseline proof](aad-cross-currency-lgm.md)
- [Current multicurrency native scope](aad-multicurrency-lgm.md)
- [Dense multicurrency forward and AAD performance](aad-multicurrency-performance.md)
- [Frozen collateral/MPOR and exercise policy derivatives](aad-collateral-mpor.md)
- [ORE-source CCS physical risk](aad-ore-frozen-source-ccs.md)

## Optional net-only portfolio compression

- [Reusable compressed portfolio and executable analytics request](super-swap-compression.md)

## Market construction and conventions

Curve components and source configuration; use the precise named source recipes, not currency defaults.

- [Risk factors and market dependency builds](market-dependencies.md)
- [Convention and Evidence Ledger](convention-ledger.md)
- [Index and coupon conventions](index-coupon-conventions.md)
- [Schedule, payment, and day count conventions](schedule-payment-conventions.md)
- [Synthetic credit inputs for closeout](credit-curves.md)
- [Raw SpreadCDS calibration](raw-credit-bootstrap.md)
- [Run-local selected credit quote index](selected-credit-index.md)
- [Bounded dual-curve IBOR bootstrap](dual-curve-bootstrap.md)
- [Bounded futures and basis builders](futures-basis-builders.md)
- [Fixed/float cross-currency source curve and public report comparison](fixedfloatccs-native-evidence.md)
- [Strike-aware FX BFRR surfaces and bounded native evidence](fx-bfrr-surface-adapter.md)
- [QuantLib curve mapping](quantlib-curve-mapping.md)
- [Pinned Exposure EUR curve prerequisites](exposure-eur-market-closure.md)
- [Pinned Exposure USD curve closure](exposure-usd-market-closure.md)
- [Exposure USD discounting under EUR collateral](exposure-usd-in-eur-market-closure.md)
- [Configured EUR curve closure](example51-eur-curve-closure.md)
- [CurveBuilding curves report coverage](curvebuilding-curves-report.md)
- [Today's-market calibration report contract](market-calibration-report.md)
- [Source-bound today's-market yield calibration and helper cashflows](source-market-calibration-reports.md)
- [Original Exposure report-market curves](original-exposure-curves-publication.md)

## Ordinary pricing and exercise contracts

Product math, resolved cashflows and source contract restrictions.

- [Configured ORE swap cashflows](example51-cashflows.md)
- [Raw GBP/USD forward scenario slice](raw-gbpusd-forward.md)
- [Isolated QuantLib historical IBOR cashflows](ql-historical-cashflows.md)
- [QuantLib overnight coupon adapter](ql-overnight.md)
- [Overnight coupon arithmetic](overnight-coupons.md)
- [European swaption prerequisite](european-swaption.md)
- [Bermudan swaption pricing scope](bermudan-swaption.md)
- [Bermudan source contract](bermudan-source-adapter-contract.md)
- [Recorded historical exercise and native settlement evidence](bermudan-historical-exercise-native.md)
- [ORE option exercise lifecycle input contract](option-exercise-lifecycle.md)
- [Exercise-aware callable swaption pricing slice](exercise-aware-callable-swaption.md)
- [Original Exposure European swaption report gate](exposure-european-swaption.md)
- [Original Exposure FRA pricing diagnostic](exposure-fra-pricing-diagnostic.md)
- [Cash bond pricing foundation](cash-bond-pricing.md)
- [Bounded callable fixed-rate bond pricing](callable-fixed-bond-pricing.md)
- [European fixed-coupon convertible bond pricing](convertible-bond-pricing.md)
- [Source-independent European equity option pricing](equity-option-pricing.md)
- [Monthly inflation swap pricing and direct risk](inflation-swap-pricing.md)
- [Mixed cap/floor and foreign IRS: ordinary pricing evidence](mixed-capfloor-ordinary.md)
- [Ordinary pricing: alternate configured regional book](ore-regional-ordinary-generalization.md)
- [Additional NPV results report contract](additional-results-report.md)
- [Original Exposure cap/floor additional results](exposure-capfloor-additional-results.md)
- [Exposure FX additional results](exposure-fx-additional-results.md)
- [Original Exposure deterministic report coverage](exposure-deterministic-report-coverage.md)

## Models, scenario generation and valuation

Mathematical kernels, clocks, measures and path/curve contracts; some documents describe retained narrower components.

- [Native exact-event compounded overnight paths](native-overnight-paths.md)
- [LGM swaption calibration](lgm-calibration.md)
- [Dual-curve EUR LGM swaption calibration](lgm-dual-curve-calibration.md)
- [Simulation kernels](simulation-kernels.md)
- [ORE simulation XML definitions](simulation-xml.md)
- [Isolated random stream contract](random-streams.md)
- [Scenario market foundation](scenario-market-foundation.md)
- [Scenario-market interface (broader design)](scenario-market-interface.md)
- [First EUR swap path valuation](scenario-pricing.md)
- [Domestic measure multicurrency Gaussian kernel](stochastic-multicurrency.md)
- [Calibrated two-factor Gaussian LGM research](gaussian-lgm2.md)
- [Stochastic domestic-measure paths](domestic-simulation.md)
- [CCS revaluation on ORE LGM scenarios](ccs-lgm-conditional-pricing.md)
- [Original CCS LGM marks checkpoint](ccs-lgm-mark-checkpoint.md)
- [Original ORE Exposure LGM path input](exposure-model-path-adapter.md)
- [Original Exposure stochastic product paths](exposure-stochastic-paths.md)
- [Raw GBP/USD forward with stochastic rates](raw-stochastic-gbpusd-forward.md)

## Exposure, collateral and XVA

Netting, once-only deflation, credit/funding, lifecycle and source-specific XVA adapters.

- [Exposure kernels](exposure-kernels.md)
- [Supplied-path endpoint CVA/DVA for original Exposure products](exposure-endpoint-xva.md)
- [Original FX, cap/floor and FRA source-bound LGM XVA](exposure-linear-lgm-xva.md)
- [Source-selected heterogeneous conditional portfolio marks](heterogeneous-exposure-marks.md)
- [Standalone funding kernel](funding-kernel.md)
- [Discrete cash variation margin and closeout](collateral-mechanics.md)
- [Trade lifecycle replay](trade-lifecycle.md)
- [Synthetic lifecycle to MPOR bridge](lifecycle-mpor-adapter.md)
- [Paired CCS/IRS and mixed option NoLag ordinary and saved replay](ccs-paired-nolag-saved.md)
- [Original pinned paired MPOR native goldens](paired-mpor-native-golden.md)
- [Extended MPOR goldens: multiple legal nets, IA/spreads, options](paired-mpor-extended-golden.md)
- [Native paired mark-depth sink and bounded performance](paired-depth-sink.md)
- [Signed MPOR flow generation](ccs-mpor-flow-generation-diagnostic.md)
- [Original Symmetric MPOR CLI report scope](ore-mpor-cli.md)
- [ORE symmetric MPOR: source-bound predecessor and CVA](ore-mpor-cva-diagnostic.md)
- [Original ORE MPOR predecessor swap marks](ore-mpor-predecessor.md)
- [Sourced USD credit and FX settlement MPOR](raw-fx-mpor-credit.md)
- [Bounded raw EUR named-index XVA](raw-named-index-xva.md)
- [Ordinary exposure and credit for stochastic GBP/USD forward](raw-stochastic-fx-credit.md)
- [Active CSA + MPOR on a mixed CCS/IRS book](active-csa-mixed-swap-validation.md)
- [Active CSA stress on heterogeneous rates/FX books](active-mixed-csa-stress.md)
- [Original Exposure CCS XVA diagnostic](ccs-xva-zero-mpor-diagnostic.md)
- [Original Exposure CCS CLI publication](ccs-cli-original-publication.md)
- [Mixed cap/floor and term IRS: common calibrated paths](mixed-capfloor-xva.md)
- [Equity mixed XVA](equity-mixed-xva.md)
- [Native mixed bond exposure](native-mixed-bond-exposure.md)
- [Native CCS composition](native-ccs-composition.md)
- [Mixed cross-currency and ordinary IRS exposure](mixed-swap-exposure-validation.md)
- [Exposure source identity and remaining recipe boundaries](exposure-source-generalization.md)
- [ORE exposure reporting clock and Basel horizon](exposure-report-basel.md)
- [Optional proxy-stratified PFE: equal-mass sampling, exact closeout marks, uncertainty and benchmark](proxy-stratified-pfe.md)
- [Notebook 18 EPE/ES and PFE sampling receipt](benchmark-results/pfe-tail-means-1210.json)

## Market risk and reporting

Risk-factor identities and transformation, scenario revaluation, report coverage and source digests.
Start with the [route-scoped ORE XML contract inventory](ore-xml-contract-inventory.md).
Physical P-measure loss-tail risk is a separate native workflow from Q-measure XVA and the ORE XML MarketRisk sensitivity reports.

- [Exact physical-market VaR/ES, including flat normal optionlets, and adaptive tail repricing](market-risk-tail.md)
- [Defensive Gaussian importance sampling for exact-price VaR/ES, likelihood ratios and measured error](market-risk-importance-sampling.md)
- [Cached exact callable and convertible benchmark versus a statistical loss proxy](market-risk-cached-bond-benchmarks.md)
- [Physical Bermudan GSR loss-proxy research, frozen budget sweep, fresh regime-shift failures and exact fallback](market-risk-bermudan-proxy.md)
- [Bounded sensitivity repricing](bounded-sensitivity.md)
- [Sensitivity arithmetic](sensitivity-arithmetic.md)
- [Sensitivity and stress XML definitions](sensitivity-stress-xml.md)
- [Original market risk: cross-currency and basis swaps](market-risk-additional-swaps.md)
- [Original MarketRisk cap/floor optionlet risk](market-risk-capfloor.md)
- [MarketRisk FX option extension](market-risk-fx-option-extension.md)
- [Original MarketRisk European swaption risk](market-risk-swaption.md)
- [SensiSmile native comparison and dispatcher boundary](market-risk-swaption-native-reconciliation.md)
- [Raw MarketRisk CDS and index CDS node scope](ore-market-risk-credit.md)
- [ORE report dispatch and completion](architecture/ore-report-dispatch-contract.md)
- [ORE-format report contracts](ore-report-contracts.md)
- [Bounded ORE curves report contract](ore-curves-report-contract.md)
- [Scoped CurveBuilding reports](curvebuilding-scoped-reports.md)
- [Run provenance](run-provenance.md)

## Portfolio validation evidence

Independent input-only runs; numbers are tied to the documented sources and analytic scope.

- [Independent economically changed portfolio validation](novel-multicurrency-validation.md)
- [Wider-currency source validation](wider-source-currency-validation.md)
- [Larger five-currency mixed swap stress](nastier-five-currency-validation.md)
- [Broader mixed rates/optionlet and money-market source books](tough-capfloor-fra-books.md)
- [Larger novel mixed swap portfolio: independent ORE evidence](tough-swap-portfolio-validation.md)
- [Mixed near-offset gross exposure stress](gross-offset-portfolio-stress.md)
- [Numerical edge stress: covariance and deep option tails](numerical-edge-stress.md)
- [PythonORE and INGOT raw EUR swap XVA comparison](pythonore-ingot-xva.md)

## Original MinimalSetup development history

Recorded intermediate diagnostics and later source-specific work; do not treat older blockers as current status.

- [Original MinimalSetup swap: bounded INGOT path/XVA diagnostic](minimal-setup-actual-swap-xva-diagnostic.md)
- [Configured currency markets in MinimalSetup](minimal-setup-configured-markets.md)
- [MinimalSetup credit and funding market inputs](minimal-setup-credit-funding-market-closure.md)
- [MinimalSetup EUR source-convention LGM fit](minimal-setup-eur-ore-prorata.md)
- [MinimalSetup EURGBP FX calibration inputs](minimal-setup-eurgbp-fx-fit.md)
- [MinimalSetup recorded cube comparison](minimal-setup-expected-output-diagnosis.md)
- [MinimalSetup GBP and EURGBP market closure](minimal-setup-gbp-fx-market-closure.md)
- [MinimalSetup GBP swaption targets](minimal-setup-gbp-swaption-targets.md)
- [MinimalSetup market and model-input diagnostic](minimal-setup-market-model-diagnostic.md)
- [MinimalSetup source-clock EUR comparison](minimal-setup-native-coordinate-eur.md)
- [MinimalSetup source-clock path and recorded EUR cube compatibility](minimal-setup-ore-compatibility.md)
- [Original MinimalSetup deterministic report bundle](minimal-setup-report-route.md)
- [MinimalSetup single-swap pathwise integration contract](minimal-setup-single-swap-pathwise-contract.md)
- [Original-grid MinimalSetup EUR observation diagnostic](minimal-setup-sobol-observation-diagnostic.md)
- [MinimalSetup Sobol Brownian bridge stream](minimal-sobol-bridge-stream.md)
- [Original MinimalSetup EUR zero curves](minimalsetup-actual-curves.md)
- [Pinned MinimalSetup EUR quote targets](minimalsetup-calibration-target.md)
- [Source-built MinimalSetup EUR proRata fit](minimalsetup-ingot-lgm-fit.md)

## Historical inventories, decisions and acceptance checkpoints

These retain earlier results and design decisions rather than replacing them with present-day claims.

- [10 December source-compatibility integration](ore-parity-wave-integration-1210.md)
- [Initial acceptance — 4 Dec 2026](acceptance.md)
- [Historical Bermudan native-report comparison](bermudan-native-report-comparison.md)
- [Deferred option-only combined risk dispatcher proposal](market-risk-option-only-dispatch-contract.md)
- [Adapter coupling audit (`da1de7b`)](adapter-coupling-audit.md)
- [Fast validation and PythonORE comparisons](fast-validation.md)
- [Original ORE curves-report coverage](original-curves-coverage.md)
- [Original ORE entrypoint blocker audit (2026-12-07)](original-entrypoint-blocker-audit.md)
- [Original ORE 11-entrypoint matrix](original-ore-11-entrypoint-matrix.md)
- [Original ORE Examples coverage](ore-example-coverage.md)
- [Original ORE example acceptance at INGOT `816ab15`](ore-example-acceptance-816ab15.md)
- [Original ORE Examples acceptance on `be1b549`](ore-example-acceptance-be1b549.md)
- [Report and source-adapter inventory](reports-layer-inventory.md)
