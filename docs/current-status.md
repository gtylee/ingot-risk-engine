# Current capability and verification status

**30 December 2026 · release preparation, source checkpoint `c3ee9e31`**

INGOT is a developer-stage Python pricing and risk engine. Choose the
interface to match the calculation:

| If you want to … | Start here |
| --- | --- |
| Price a typed portfolio or run the ordinary native swap analytics | [`ingot.run(AnalyticsRequest)`](native-python-api.md) |
| Run an existing supported ORE input with its configured reports | [ORE XML CLI](cli-compatibility.md) |
| Compute derivatives on explicit resolved inputs, with optional CPU Torch | [AAD APIs](aad-architecture.md) |
| Run net-only XVA on a large eligible linear portfolio without constructing each trade's full cube | [`ingot.run(CompressedAnalyticsRequest)`](super-swap-compression.md) |
| Compute native same-as-of physical P-scenario VaR and ES | [Exact and adaptive market risk](market-risk-tail.md) and [optional Gaussian importance sampling](market-risk-importance-sampling.md): later risk-wave source and statistical benchmark scopes, separate from the ORE acceptance matrix below. |
| Produce paired collateralised XVA from source XML or replay saved native cubes | [Paired MPOR scope](ccs-paired-nolag-saved.md), [independent native goldens](paired-mpor-extended-golden.md) and [CLI completion rules](cli-compatibility.md). |
| Explore calibrated two-factor rates | [Explicit Gaussian LGM2 research route](gaussian-lgm2.md): local term swaps and static uncollateralised CVA/DVA/PFE, not an ORE XML engine substitution. |
| Estimate a PFE quantile with a nominal pool and selected exact paths | [Proxy-stratified PFE](proxy-stratified-pfe.md): optional one-event, equal-mass statistical estimator using exact net/closeout marks; not default full-path nearest-rank PFE or a new XVA acceptance gate. |

These share financial components but have different validated capability
boundaries. The optional tensor and compressed paths do not silently replace
the ordinary dispatcher. The eleven original ORE acceptance results and December 10 wave below
remain historical, economically scoped comparisons, not a fresh complete
rerun. Earlier full-suite receipts retain their own revisions and scope.
Release preparation adds focused native evidence and regression coverage, not
a claim of complete ORE compatibility or a release-wide test receipt.

## How to read evidence

| Evidence label | What it means |
| --- | --- |
| **Strict bounded pass** | Every declared key/schema, text field and numerical tolerance passed for the specific report comparison. Not necessarily byte equality of every file. |
| **Economic agreement** | The tested monetary and risk results agree within explicitly reviewed economic scale/rounding; remaining residuals or transport differences are recorded. Not strict stochastic parity. |
| **Partial / diagnostic** | A named product, analytic, source configuration or report subset was implemented and tested. The rest of the request remains incomplete. |
| **Component / synthetic test** | Unit, mathematical or deliberately constructed test; not an independent native reference run. |
| **Unsupported** | The configuration, requested feature or dependency is not represented. It must reject, not silently emit a zero or substitute another configuration. |

A green Python test suite is an important regression gate, **not** fresh
native ORE parity. Evidence belongs to a particular commit, input hashes,
executable, requested analytics, path count, grid and tolerance. Native ORE
and PythonORE run in separate input-only processes; no native output is a
pricing input. See [validation infrastructure](validation-infrastructure.md).

## Supported lanes at a glance

| Capability | ORE source-file route | Native Python request (`run`) |
| --- | --- | --- |
| Curve construction | Configured direct zero, discount/projection OIS/IBOR helpers, selected FRA, tenor-basis, FX-forward/basis and ratio recipes, credit and inflation curves for bounded sources. | Dated log-linear discount curves and typed deposit/swap quote recipes with named dependencies. |
| Ordinary pricing | Selected fixed/term and overnight IRS, FRA, deliverable and scoped cash-settled FX forwards, FX swaps, selected FX options, CCS including reset notionals and fixed/float curve recipes, caps/floors/collars, swaption/callable, and [fixed/CPI zero-coupon redemptions](zero-coupon-cpi-redemption.md) for ordinary NPV/future cashflows; not all combinations. | Same reporting-currency fixed/term and overnight swaps; cash bonds including amortisation, stepped/multi-index coupons and selected ex-coupon terms; CPI-linked bullets, deterministic mortgage pools, bond forwards and established bond repos, Hull–White/G2 callable and convertible bonds and European equity options for selected contracts. |
| Simulation | Source-fitted multi-currency LGM/FX, calibrated market roles, exact/moving implied curves and selected Sobol coordinates; scoped trailing-factor projections are identified. | Explicit caller-supplied single-currency LGM parameters and event-date grid for local fixed, term and scoped simple compounded overnight swaps; distinct discount/projection curves and clocks. |
| Conditional product marks | Named term IRS, averaged/compounded overnight, FRA, FX products, CCS, normal and selected Black optionlets, and exercise lanes; see actual composable subset below. | Fixed/term-IBOR and scoped simple compounded overnight swap path marks in the ordinary request; the explicit multicurrency, AAD and compressed lanes below have separate scopes. |
| Static credit / XVA | Source-bound survival/recovery, netting, once-deflated exposure, unilateral/bilateral CVA/DVA, and explicitly selected funding fields on represented routes. | Static bilateral uncollateralized CVA/DVA over exact netting-set credit configurations. |
| Exercise | Original physical/cash European, Bermudan and supported American observation conventions, callable swap, source physical Bermudan broken coupons and penalties. | Deterministic selected Hull–White/G2 callable and convertible bonds, not native swaption/XVA integration. |
| Collateral / MPOR | Source-bounded ordinary ORE XML CLI publishes active cash-CSA reports with native net cubes, profiles, static credit, named funding and Symmetric Marginal allocations where separately verified. Selected CCS/IRS and term cap/floor–IRS books support paired NoLag source generation and saved replay, including bounded multi-netting, directional terms, signed flows and timing variants described below. A signed opening IM balance is scoped to the isolated CCS balance-row case described in [paired CSA profiles](paired-streamed-csa-profiles.md#opening-im-witness-and-typed-request). Recorded cash/physical Bermudan nets have their own narrow ActualDate/NoLag/BothPay witness. | There is no general typed `run` CSA/MPOR workflow. `ActiveCsaMporRequest` accepts resolved caller-owned inputs for the same bounded CCS exposure path. Opening IM is limited to one isolated balance row with zero opening VM; dynamic IM and arbitrary mixed-product/collateral combinations remain unsupported. |
| Sensitivity and stress | Selected configured raw and built-node risk, par conversion/Jacobian, delta/gamma/cross-gamma, stress on represented raw factors; mixed MarketRisk source results are partial. | Quote and zero-node NPV bump/rebuild risk on swaps, not XVA Greeks or model calibration. |

These are **source capabilities**, not a Cartesian product of all rows in
the table. A contract and configured market must resolve their actual
historical fixings, index/calendar/day-count, currency/FX roles, model and
credit dependencies. An unsupported analytic can make an otherwise valid
pricing request incomplete.

## Late-December source and transport extensions

These are **bounded** capabilities at the release-preparation checkpoint.
Keep their independent input identities and report tolerances, rather than
extrapolating the individual controls to arbitrary combinations.

| Capability | Current evidence and limit |
| --- | --- |
| Source selection and XML controls | Configured `Setup.inputPath` is authoritative for scoped CSA binding; conflicting sibling files are not substitutes. Legacy predecessor layouts retain explicit restrictions. Native boolean aliases and effective defaults are parsed before the covered reports are selected. See [CLI scope](cli-compatibility.md) and the [route-specific XML inventory](ore-xml-contract-inventory.md). |
| Fixed/CPI zero-coupon redemption | [Scoped deterministic original XML](zero-coupon-cpi-redemption.md) supports the fixed-first compounded full redemption and CPI final indexed redemption pair. Fresh pinned ORE present/altered and missing-base-fixing controls matched or refused as appropriate; altered NPV €121,269.508348 (£110,134.872716). Source-path/drift guards and the separate existing CPI/YoY native pricing/direct-risk regression passed. No redemption sensitivity, simulation or XVA parity is claimed. |
| Paired ActualDate and StickyDate | [Ordinary and saved CCS NoLag](ccs-paired-nolag-saved.md) supports daily 2W agreements, selected multi-active/inactive legal sets, directional EUR thresholds/MTAs and bounded foreign USD cash collateral on EUR books. ActualDate supports four signed payment modes when their required depths are supplied; StickyDate uses frozen-clock NonePay without stored flows. |
| Variable MPOR and fixed IA/spreads | Selected 1W/2W/3W paired ActualDate, same-currency zero-term weekly schedules. Separately, single EUR daily 2W agreements admit signed fixed IA and directional remuneration spreads. Crossed extended timing, IA/spreads and multiple agreements or options are not implied; nonpaired replay retains daily 2W timing. |
| Paired term cap/floor and IRS | [Mixed option source](mixed-capfloor-ordinary.md) covers one EUR cash agreement, EUR term cap/floor plus USD IRS, ActualDate BothPay and StickyDate NonePay without signed flows, and scoped long single-strike signed ActualDate. Native short/collar signed-flow defects are refused rather than reproduced. |
| Ordinary CI native receipts | [Original paired goldens](paired-mpor-native-golden.md) and [extended native goldens](paired-mpor-extended-golden.md): eleven added bounded witnesses, 677 recorded native rows, selected VM/depth/profile coordinates and full summary rows; separate opt-in all-path native comparisons. Known exact-coordinate display differences and the pinned native loader's dropped first aggregation datum remain documented. Ingot saved-cube replay reproduces its financial output without pretending the native loader defect is economic truth; auxiliary re-export remains incomplete. |
| Resource and performance changes | [Selected credit index](selected-credit-index.md), [paired depth sink](paired-depth-sink.md), [forward Sobol cursor](simulation-kernels.md#forward-source-sobol-cursor). Exact native rank PFE, streamed legal-net output and bounded saved-cube decoding retain full-population semantics. The production source simulation still uses the full parent paths; the opt-in mark-slab proof does not lift either paired million-cell guard. See [performance evidence](performance.md#late-december-scoped-performance). |

Named funding and marginal allocation, arbitrary MPOR calendars, compound
legal identities, general opening-balance combinations, dynamic initial margin
and future exercise are **not** newly supported on paired routes. The original and extended
goldens are independent evidence for the stated combinations, not all
possible XML inputs.

## 10 December source compatibility wave

The [integration checkpoint](ore-parity-wave-integration-1210.md) records the
focused evidence for this candidate and the scope still outside it.

| Business objective | Represented route and evidence boundary |
| --- | --- |
| Settle an FX forward, or exchange and reverse currencies in an FX swap | Ordinary XML resolves the explicit FX index, fixing and settlement dates, and aggregates near/far legs into one trade. Scoped tests cover signed cash settlement, fixing and physical cashflow rows; no general NDF or stochastic FX-swap parity claim. |
| Price a fixed/float cross-currency swap with a source-driven foreign discount curve | [TRY fixed/USD floating source](fixedfloatccs-native-evidence.md): native and public CLI base, +10bp coupon, +1bp calibration quote NPVs agree at print precision; 240 sampled discount factors within 4.10e-14. Other cross-currency recipes remain separately scoped. |
| Report the core ordinary calculation even when a side report is unavailable | [CLI completion](cli-compatibility.md#interpreting-completion) distinguishes core analytics from the complete manifest. The ordinary term-swap source XVA route and fixed/float CCS route have focused integration coverage. |
| Carry a recorded Bermudan cash settlement or value supported overnight underlying exposure | [Historical exercise](bermudan-historical-exercise-native.md) verifies the exercise record and settlement; [overnight observation rollback](bermudan-swaption.md) has a fresh native raw-cube regression for a bounded compounded-ON trade. The recorded cash/physical scope includes pending cash and surviving whole physical coupons in paired ordinary reports and premium-free cube checks. The pinned ORE build's extra outstanding-premium PV is an intentional exception. Separate unchanged-input tests reconcile active ActualDate/NoLag/BothPay netting and nonzero CVA for cash-only and physical-only nets; a single bounded same-net cash/physical fixture also matches native, and three-arm controls verify simulation-role credit selection. Future exercise, mixed nets containing other products and unproven closeout modes are outside this boundary. |
| Reprice selected Black cap/floor optionlets along scenarios | [Overnight cap/floor ORE parity](overnight-capfloor-ore-parity.md) checks raw XML ordinary reports and simulation separately: a EUR-EONIA cap matches 325 cube cells over 82 dates at source precision. Refining only the simulation curves moves native cube t0 from `-1.0114` to `-0.9816` while leaving report NPV at `-0.971796`. Started EONIA and alternate SONIA cases establish narrower coverage; some near-fixing path residuals and supplemental reports remain open. |
| Price and stress an option on a volatility smile | [Normal swaption SensiSmile](market-risk-swaption-native-reconciliation.md) matches named ATM-only and strike-spread factor rows in fresh native cases through the dedicated adapter. [FX BFRR](fx-bfrr-surface-adapter.md) checks strike-aware vol and RR/BF mutations with supplied selected curves; full Products raw-curve/option parity is open. The scoped EURUSD + EUR-ESTER AMC simulation exited 139, including with one thread; ordinary pricing reports completed, so this is not stochastic BFRR path evidence. The combined MarketRisk and option-only public XML paths have separate gates. |
| Publish classic XVA sensitivity reports | Fresh pinned native raw-only CCS testing compared 726,003 cube rows within the declared bound and produced byte-identical XVA reports. A separate two-currency reverse-payer active-XVA case retained nonzero DVA (97,297.90), 33 zero-shift and 39 par keys; FX-vol residuals were 0.25 / 0.2491. The inactive-XVA classic CVA comparison had 33 / 39 keys and residuals 0.16 / 0.1608. These are distinct bounded cases, not combined-basket parity. |

The StickyDate/NoLag MPOR bridge and classic `xvaSensitivity` dispatch are
integrated locally with bounded raw-source evidence. See the integration
checkpoint and [MPOR CLI contract](ore-mpor-cli.md) for scope and residuals.

## Optional tensor/AAD lanes (separate from the default dispatcher)

| Verified opt-in capability | Scope / evidence |
| --- | --- |
| Deterministic NPV AAD | Shared float64 NumPy/Torch fixed/term-IBOR swaps, FRAs, deliverable FX forwards and Bachelier/shifted-Black optionlets on explicitly resolved inputs. |
| Market-quote NPV AAD | Source-resolved deposit/swap bootstrap Jacobian and bounded implicit calibration adjoint, independently verified by full native quote rebootstrap. Not all helper families; the stochastic bridge below is separately scoped. |
| Frozen-model stochastic XVA AAD | Local fixed/term-indexed swaps, scoped simple compounded overnight swaps in the sparse graph, and deliverable FX forwards under explicit multi-currency LGM/FX dynamics, static bilateral credit, complete legal netting and domestic deflation. Physical built zero nodes and oriented FX spot leaves; no model/credit recalibration. |
| Stochastic curve-quote risk | Implicit deposit/swap curve adjoint projects the fixed-model NPV/CVA/DVA physical node cotangents to raw quote units. FX spot leaves remain explicit; no joint model recalibration. |
| Model-risk AAD | Regenerated ordered LGM/FX paths for native local swaps and deliverable FX forwards: alpha, kappa, sigma and interior correlation directions on fixed source curves, static credit and CRNs; separate resolved local normal/Black volatility-basket projections. No arbitrary ORE model basket or joint quote/model recalibration. |
| Frozen policy kernels | Native collateral transfer masks and exact-date MPOR replay on typed already-netted marks; physical exercise payment replay on native stopping events. Stable-branch derivatives only, not switch risk or a combined heterogeneous graph. |
| Source CCS physical risk | Explicit source-bound graph for the CCS partition, continuous-zero parallel curve shifts and modeled FX spot levels; frozen parameters, IR states, fixings and static credit. Separate from full XML dispatch and not the raw quote axis. |
| Optional ORE XML Torch forward | Explicit `--scenario-backend torch-cpu` for eligible source-selected CCS-containing swap books with inactive CSA. Native report schemas, global PFE and storage conventions are preserved; no full-workflow AAD. |
| Dense CPU stress | 1,000 mixed trades, five currencies, 2,048 paths and 243 dates. Existing block arithmetic forward-only objective harness 11.28s (786MiB peak), all three objectives × 22 Greeks 35.35s (897MiB peak) including preparation. No full raw cube, PFE, CSA, model calibration or ORE report timing. |

See [optional AAD architecture](aad-architecture.md),
[multicurrency source scope and native all-bump checks](aad-multicurrency-lgm.md)
and [exact stress and benchmark provenance](aad-multicurrency-performance.md).
These native synthetic source receipts are not new C++ ORE example
comparisons or evidence of unrestricted original XML compatibility.

## Optional net-only compressed execution

The explicitly prepared [compressed portfolio and executable request](super-swap-compression.md)
separate reusable contractual coefficients from model/market/scenario
selection. Current execution supports local fixed/term-indexed IRS and plain
deliverable FX forwards with native multicurrency LGM and static bilateral
credit. Complete legal-net profiles and XVA avoid a full per-trade cube;
individual trade drilldown uses the original event/path identity. Exact
contractual coefficient aggregation changes summation order and therefore
does not claim native ORE per-trade float32 cube/report equality. This is
not automatic compression of ordinary `AnalyticsRequest`, XML, optional
products, CSA/MPOR or a general alternative model implementation.

## The eleven original ORE acceptance goals

The selected original examples (ORE source pin
`bf423b2bfe863914618ff8062a28c58038a0d0ab`) were economically accepted within
their agreed, independently tested scopes. This is not eleven fully complete
original-flag/side-report manifests, and no aggregate strict-pass count is
asserted here. Older matrix and blocker files are historical snapshots.

| Original XML | Economic evidence | Important remaining boundary |
| --- | --- | --- |
| `Legacy/Example_51/Input/ore.xml` | [Strict requested NPV/flows](cli-compatibility.md): 2 trades, 308 flows, unchanged launcher. | Native unrequested auxiliary files are not all reproduced. |
| `MinimalSetup/Input/ore.xml` | [Matched source pricing, exposures and XVA](original-ore-11-entrypoint-matrix.md): 1,000 paths, CVA €19,958.58, DVA €24,672.55 at printed precision. | Cube/scenario and Basel residuals; the original receipt still distinguishes diagnostic from strict pathwise acceptance. |
| `CurveBuilding/Input/ore_discountratio_eur.xml` | [Ten configured curves](curvebuilding-curves-report.md), both forwards and [calibration-helper evidence](market-calibration-report.md); economic residuals are rounding-scale. | Exact byte equality is not asserted; retain original reported field precision. |
| `CurveBuilding/Input/ore_consistency_ois.xml` | [All 37 curve columns computed](curvebuilding-curves-report.md) including six native inflation series; core in-scope rate curves agree closely. | BANK credit survival gap, deferred/duplicate portfolio rows and incomplete calibration companion; not a full report gate. |
| `Exposure/Input/ore_ccs.xml` | [Source calibration and path marks](ccs-xva-zero-mpor-diagnostic.md), 726,000 future marks; net CVA €210,959.66. | Economic storage-scale comparison, not a universal collateral or strict complete side-report gate. |
| `Exposure/Input/ore_fx.xml` | [Live FX marks, ordinary pricing and CVA](exposure-linear-lgm-xva.md): scoped 1,000-path native comparison; CVA €29,383.59. | Trades with no outstanding contractual cashflow are excluded; premium-only option exposure remains live. Selected curves/calibration side reports remain separately scoped. |
| `Exposure/Input/ore_fra.xml` | [FRA/averaged OIS stochastic and funding](exposure-linear-lgm-xva.md): CVA €69,358.25, DVA €167,799.42, FBA/FCA. | One funding cent residual and broader side-report completeness. |
| `Exposure/Input/ore_capfloor.xml` | [Calibrated normal optionlet path marks](exposure-linear-lgm-xva.md), 129 cashflows and 1,624 additional-result rows. | Specific optionlet strips, fixing/settlement terms and requested side-report scope. |
| `Exposure/Input/ore_swaption.xml` | [Original observation exercise families](exercise-aware-callable-swaption.md), separately validated physical/cash and callable lifecycle, plus the new source fees/broken-coupon case. | Economic, not strict stochastic equality; native observation wrapper differs from contractual-date economic fee/coupon ledger. |
| `ExposureWithCollateral/Input/ore_mpor.xml` | [Owned precursor, Symmetric MPOR and marginal allocation](ore-mpor-cli.md): CVA €14,631.75, DVA €24,385.14, named funding and collateral. | Source-specific predecessor lineage, marginal rounding/loader residuals, partial report coverage; no general collateral mode. |
| `MarketRisk/Input/ore_sensi.xml` | [21-trade combined slice](bounded-sensitivity.md): 879 raw and 667 par risk rows exact, 15,473 scenario keys; 2 joint scenarios differ by one cent. | Credit tranche, index CDS option and source SIFMA missing simulation index excluded; ordinary NPV/flows/curves still deferred. |

The [older original 11-entrypoint matrix](original-ore-11-entrypoint-matrix.md)
and [previous blocker audit](original-entrypoint-blocker-audit.md) retain the
original errors and times for reproducibility; do not use those earlier
static classifications as the current feature list.

## Broader portfolio tests: beyond the original examples

These cases deliberately change the original trade economics and validate
new combinations rather than simply replaying the accepted examples.

| Independent source case | Observed result |
| --- | --- |
| 12-trade heterogeneous unsecured book (EUR/USD/GBP; IRS, plain/reset CCS, FX forwards, cap/collar, FRA, averaged/compounded ON) | [Actual original CLI](heterogeneous-exposure-marks.md) completes with 12 NPVs, 298 flows, 15,564 raw/3,891 net marks at 16 paths, 15 XVA rows matching native print precision. |
| 14-trade optionlet/IRS and 12-trade FRA/overnight mixed books, five currencies, 128 paths | [Fresh paired cases](tough-capfloor-fra-books.md): all 17 and 15 XVA rows respectively match native print precision; optionlet, FRA and overnight variants retain their own exact source boundaries. |
| 32 local/resettable CCS and IRS, five currencies, 512 paths | [Five-currency near-offset stress](nastier-five-currency-validation.md): 33 XVA rows byte-identical, net CVA €344,265.15 versus standalone gross €3,087,669.67; both complete requested analytics. |
| 16 heterogeneous trades, five legal nets, four active CSAs, up to 128 paths | [Active mixed-CSA stress](active-mixed-csa-stress.md): 165,904 keyed raw marks in the largest case, profile max €0.01, native netcube within float32 ULP, net XVA to cents; active DVA/funding also matched. General exercise mixed into this stress portfolio remains unsupported; only the bounded recorded cash/physical Bermudan net described [here](bermudan-historical-exercise-native.md) is covered. |
| 84-swap, 5-netting-set near-offset projection, 128 paths, monthly grid | [Stress projection](gross-offset-portfolio-stress.md): 2,602,068 reported raw marks, 154,885 net marks, all 89 XVA rows byte-identical at its tested baseline. |
| 32-swap active CSA/MPOR, 5 currencies, 128-path EUR and 16-path GBP CSA variants | [Net CVA comparison](active-csa-mixed-swap-validation.md): €21,128.85 and €22,213.73 at native display precision respectively. Foreign collateral is converted along selected scenario FX paths. The historical report records the earlier partial publication; current full ordinary-report coverage is documented in the active mixed-CSA stress evidence. |
| Three-currency market risk, five trades | [Multi-pair source risk](market-risk-additional-swaps.md): 120 raw, 137 par and 1,907 scenario rows exact, 144 par rates, 146 selected factor rows. |
| Ordinary pricing, six currencies | [Wider currency source](wider-source-currency-validation.md): 12 IRS and five FX forwards independently reconciled. Modern 14-currency fixture is native-valid but still rejected by INGOT. |
| Source physical Bermudan and callable fees, 8 paths | [Broken-coupon/penalty case](exercise-aware-callable-swaption.md): byte-identical ordinary NPV, 98 flows, 1,298 keyed marks, net CVA €119,566.59 vs €119,568.59 (0.00167%). |

**The full mixed 128-trade stress book is not supported.** Native ORE
successfully priced 60 IRS, 24 CCS, 20 FX forwards, 16 collars and 8 exercise
contracts in five legal netting agreements with EUR/USD/GBP CSA terms. Its
128 NPVs, 3,086 flows, 1,327,232 raw marks and 133 XVA rows are a new
independent target, not INGOT evidence. The smaller portfolio projections
above preserve their own explicit terms and distinguish static unsecured,
active collateral diagnostic, and exercise-aware lanes. No result from a
projection counts as acceptance of the full original stressed book.

## Current performance options

- The [matched full-publication benchmark](performance.md)
  on 84 swaps, five currencies, 2,048 paths and 243 dates took 70.686s before
  the report optimization and 35.099s afterwards; all 109 files were
  byte-identical (2.425GB). A separately configured lean report run at
  `b511c9d` took 12.968s, producing 103 files (1.69MB), all byte-identical to the
  lean baseline. The expensive scenario calculation still runs. See the
  [exact output controls](cli-compatibility.md#lean-ccs-containing-swap-reports).
- The 100,000-trade synthetic [net-only compression benchmark](super-swap-compression.md)
  took 4.476s for compilation plus evaluation with 0.555GiB peak RSS. This is
  a different workload and output contract, not a measured speedup over a
  fully uncompressed per-trade 100,000-trade run.

## Not yet a general ORE replacement

- Full source-file analytics and report coverage for every configuration,
  including the 128-trade heterogeneous active-collateral/exercise stress.
- General dynamic credit, wrong-way risk, initial margin/MVA, KVA, regulatory
  capital, collateral security selection and every CSA/MPOR convention.
- All exercise histories and settlements, arbitrary fractional-notional
  exercise, exotic/structured products, every volatility and curve recipe,
  arbitrary inflation/credit/commodity/equity joint dynamics, and 14-currency
  modern source configuration coverage.
- General native Python multi-currency calibration/XVA or bond/equity risk.
  Explicit frozen LGM/FX and compressed native requests cover selected linear
  portfolios; source-file routes have broader tested product/analytic combinations.
- General stochastic quote/model/credit sensitivity, switching-policy or PFE
  derivatives, combined collateral/exercise model adjoints, ORE XML AAD
  dispatch and broad production performance/sign-off. Separately prepared
  curve-quote, model-risk, CCS, and frozen-policy slices are documented above.

## Historical engineering checkpoint (9 December)

At exact local engineering candidate `cf3b9b35edf07e100d762d419b3926ebaa76918c`,
the portable 24-process unit suite passed **2,720 tests** (141 expected
skips, no failures) across 300 modules: 136.924s execution plus 4.403s
collection. The final `5d535c6` changes only the independent compression
validator; all four validator tests passed separately. In the real CPU
Torch environment 370 focused tests passed. The non-native integration
gate passed six tests with 111 opt-in tests skipped. The architecture gate
reported zero findings. These are local receipts; the hosted CI outcome
for the final candidate is separate. No fresh eleven-example native run
is implied. See [test instructions](parallel-unit-tests.md) and
[performance evidence](performance.md) for explicit comparison scopes.

For the corresponding calculations and constraints, use the
[documentation index](README.md). For running the engine, start at the
[repository README](../README.md).
