# INGOT 0.3.0 release notes

Release preparation, 30 December 2026. This document describes the cumulative
engineering changes since 0.2.1 through the integrated source checkpoint
`c3ee9e31`. It is not a tag or publication receipt, and does not assert results
for later integration work until the final release tree is verified.

## What's new

- **ORE source and reporting contracts.** More consistent native input paths,
  selected CSA files, boolean/default semantics, date/calendar and as-of
  payment controls, report selection, transactional publication and source
  fingerprints. Supported ordinary FX/CCS, scoped mixed products and selected
  yield-curve configuration overrides use configured dependencies rather than
  implicit sibling files or currency defaults. See
  [ordinary CLI](cli-compatibility.md) and [XML evidence](ore-xml-contract-inventory.md).
- **Fixed/CPI zero-coupon redemption swaps.** The earlier bounded ordinary
  fixed-first compounded/full-notional versus CPI final-exchange product
  is ported to the current source-binding and publication architecture.
  Fresh ORE present and altered-base fixing NPV/cashflow rows matched within
  the stated native field tolerances; missing required history refuses
  publication without replacing the previous reports. The existing CPI/YoY
  native pricing/direct-risk regression also passed. This is an ordinary
  deterministic product scope, not redemption sensitivity, simulation or XVA.
  [Native redemption evidence](zero-coupon-cpi-redemption.md).
- **Exposure, collateral and saved XVA.** Scoped ordinary-rate/FX routes gain
  source-selected credit and exposure evidence. The ordinary paired NoLag
  CCS/IRS and mixed term cap/floor–IRS routes now cover selected active/inactive
  legal-netting configurations, ActualDate signed payment modes, frozen-clock
  StickyDate, EUR directional thresholds/MTA and bounded USD collateral on EUR
  books. Variable weekly timing and fixed IA/remuneration spreads each have
  independent scope. Later validation includes native signed-depth storage,
  correct covariance/event identities and source-bound saved-cube replay.
  [Paired source and replay contract](ccs-paired-nolag-saved.md) ·
  [First native goldens](paired-mpor-native-golden.md) ·
  [Extended native goldens](paired-mpor-extended-golden.md).
- **Market risk and calibration.** Selected rates-only LinearZero risk,
  bounded par-stress inversion/reporting, source-bound mixed MarketRisk
  inventory, configured curve overrides, selected source-calibration reports
  and historical FX replay. Each remains a named and verified source slice,
  not arbitrary ORE risk factor or instrument compatibility.
  [Market risk and reports](README.md#market-risk-and-reporting).
- **Less repeated work.** Run-local credit/fixing source reuse, exact bounded
  global PFE, immutable dense active-CSA path storage, observation-date margin
  projection, direct legal-net output, bounded cube input decoding, a forward
  Sobol cursor and the paired native-depth result sink. See
  [late-December performance evidence](performance.md#late-december-scoped-performance).
  No universal speedup or end-to-end simulation streaming is claimed.
- **Independent checking.** The extended paired golden lane records eleven
  independently executed native cases and 677 selected financial rows at
  pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab`. Native reference
  coordinates, legal IDs, source hashes, bounded display differences and
  replay limitations remain explicit. The full live native differential is a
  separate optional gate. Historical exact revision/benchmark receipts are
  not relabelled as 0.3.0 evidence.

## Deliberate boundaries

- ORE XML support is not a Cartesian product: do not combine arbitrary
  collateral currency, timing, IA/spreads, funding, allocation, exercise, IM
  or product controls. Paired mixed option signed flows cover the witnessed
  long single-strike books; short and collar signed-depth native defects are
  rejected. Compound legal identities, unverified mixed hedges and full
  original-report parity are not implied.
- Inspect the manifest as well as exit status. Scoped saved replay preserves
  its selected transport inputs and can return 255 for incomplete supplemental
  outputs. The pinned native aggregation loader drops its first observation;
  Ingot does not reproduce that defect as an economic calculation.
- Production paired source simulation retains full-width paths. The compact
  paired mark sink and independently checked opt-in slab proof do not remove
  the one-million union-mark and aggregation-cell guards. Full 242-monthly-date
  three-trade, 2,048-path paired execution remains outside the verified bound.
- The CPU Torch forward option and explicit AAD, compressed net-only, optional
  statistical PFE, physical market-risk and two-factor research APIs each have
  separate contracts. They do not silently replace default XML analytics.
  [Current capabilities and limitations](current-status.md).

## Verification and packaging

0.3.0 metadata uses the existing dependency lock and optional extras. Follow
[the release gate](packaging.md#release-gate) on the final integrated
candidate: full relevant CI, locked and installed-artifact checks (including
optional CPU Torch), fresh notebook runs under their stated environments,
and source/wheel/sdist digests. The release-preparation documentation audit
checked relative links, script references, all 22 notebook code sources and
295 distinct INGOT imports across notebook/example sources. Fresh execution
then passed **22/22 notebooks (226 code cells)**, including every optional
raw-source, CPU Torch AAD and SciPy lesson. The lesson 18 export was corrected
and rerun without changing the historical benchmark archive. See the
[notebook execution receipt](../notebooks/README.md#release-030-notebook-execution-30-december-2026).
Separately, **22/22 installed-wheel example checks** passed, including real
historical replay against the pinned trade P&Ls; see the
[installed-example receipt](evidence/installed-examples-0.3.0.md). These are
bounded candidate execution results, not full native ORE verification.

The integrated candidate `c93b7f1a49724567a470a9a08b96ce8f37e5762c` also built
both distributions from the locked dependency environment and passed **142
focused installed-wheel tests**, including the recovered source calendar,
MarketRisk, observation CSA, diagnostics and native fixed/CPI redemption
regressions; architecture checks reported zero findings. Candidate version
and CLI were both 0.3.0. The subsequent documentation-only receipt does not
change executable source. Tag only after the final merged tree and fresh
Linux CI/package-smoke gates are verified.
