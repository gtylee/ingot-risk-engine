# Exposure source identity and remaining recipe boundaries

The shared Exposure market adapter no longer identifies a supported run
by the name or hash of an example XML, portfolio, market-references file,
historical-fixing file or pricing-engine file. It starts from explicit
source configuration, records the actual source SHA-256 values, and
checks those identities when reusing assembled objects. An optional
`Setup/calendarAdjustment` file remains discoverable and source-bound.
The original Exposure report command checks this file before any valuation:
empty files and verified no-op directives on built-in calendars are allowed;
effective edits, custom calendars and ambiguous inputs are rejected. The
command does not publish NPV, cashflows, curves or XVA for such a request.
Applying an adjustment only to a simulation grid does not establish
calendar parity for the market build or other reports. The separate
configured deterministic swap route retains its existing calendar support.
Unsupported product families, missing market objects, inconsistent curve currency
references and unavailable quote recipes remain explicit errors or
missing market dependencies.

Portfolio currencies, floating indices, FX pairs and FX conversion to the
configured report base come from trade terms and selected market roles.
Discount/projection closure uses the existing generic raw helper recipe;
FX ATM volatility resolves the actual selected pair, source files, curve
configuration, tenor quotes and calendar, instead of requiring an original
directory or specific pair. BFRR volatility is reconstructed from the
selected smile axes and can be compared standalone. The ordinary option
adapter queries the selected BFRR surface at the contractual strike and
expiry; end-to-end native raw-source option parity remains open where
required source curve recipes are unavailable. See [BFRR evidence](fx-bfrr-surface-adapter.md).
Unrepresented smile/config fields fail closed.
The raw CCS compiler now validates exact supported XML field shapes,
source notionals, schedule, term-index currency, distinct leg currencies
and selected FX reset conventions. It no longer requires three specific
trade IDs or a fixed portfolio/convention byte hash. Historical fixings
come from the configured file and actual contract index set.

## Verified source cases

- The unchanged original CCS run was staged in a new CustomBook directory
  as renamed.xml, with only source files. All previously supported reports
  were computed; xva.csv is byte-identical to independently saved native
  ORE. The usual incomplete status is retained for unsupported inflation
  curves and the full today's-market calibration companion.
- In a separate raw-only copy, changed the specified notional from
  88,312,931.57 to 90,000,000, changed counterparty/netting set to the
  configured CPTY_B with an inactive zero-MPOR policy, and changed the
  simulation to seed 43 with 64 paths. The renamed input produced ordinary
  pricing/cashflows, simulation cubes, exposure, CVA and CPTY_B collateral
  and sensitivity report artifacts with the same explicit report blockers.
  This is a genuine recomputation, not an assertion of native parity for
  the modified book.
- A separate source market test uses a GBP/USD FX-forward portfolio,
  alternate collateral_inccy pricing selector, and selected source spot
  and discount curves. The market binds both currencies and reciprocal
  conversion correctly. It does not imply the older FX product-specific
  deterministic reporting adapter supports every such contract.
- Valid changed source engine/quote-file content is recorded in source
  identity; mutating a bound file afterward is rejected. An unsupported
  smile surface, wrong source file, unsupported product or reset currency
  and unrepresented CCS gearing is rejected.

## Remaining source generality work (separate lanes)

1. Generic selected cross-currency recipes now support resettable basis swaps
   when the FX pair, selected curve, quote orientation and tenors, and
   resettable flat-leg orientation agree with the configured source and target
   currencies. Unsupported convention fields such as PaymentLag and EOM are
   explicit curve blockers. Other resettable orientations, resettable
   payment-lag/lookback variants, and mixed domestic
   plus cross-currency curve segments remain unsupported. The bounded USD6M
   multi-payment tenor-basis recipe in `exposure_usd6m.py` and its
   `exposure_usd.py` / `exposure_eur.py` dependency builders still have fixed
   source economics/date/digest requirements. Generalizing those remaining
   recipes requires new quote and schedule coverage, not deleting their
   existing guards.
2. `adapters/report_inputs/exposure_fx_source.py` and
   `exposure_fx_market.py` retain original FX portfolio and engine/source
   selectors. Migrate their pricing contract and report classifications
   to resolved raw source identity independently of the market stage.
3. `adapters/report_inputs/exposure_fra_source.py` and the original FRA
   diagnostic/source wrappers retain bounded trade/report conventions.
   Replace those with resolved trade contracts and source request checks.
4. The cap/floor source product adapter remains bounded to the represented
   USD optionlet curve and source pricing conventions; the generic market
   selector does not imply arbitrary cap/floor surface support.
5. The CCS compiler and source paths are now generic, but the older
   deterministic diagnostic/report money-unit fields and legacy two-factor
   path route still declare EUR/USD, the represented valuation clock/date,
   and source report-contract limits. Broad all-currency CCS valuation
   requires those typed report/model boundaries to be migrated and tested.
6. The independent ExposureWithCollateral/MPOR curve report inspection
   remains a bounded source route outside this market selection change.

The numerical comparisons above retain their original checkpoint scope.
See [current completion semantics](cli-compatibility.md#interpreting-completion)
for the later original-report dispatcher.

Market reuse preserves the actual quote-key digest and maximum helper
repricing residual for each generic source-built curve. CCS and linear
calibration receive that typed evidence with the already assembled curve
objects. The original CCS case now retains evidence for 14 generic curves
(including the now generic EUR6M build) rather than losing evidence when
the broader market stage precedes calibration.
