# Scenario repriced XVA sensitivities

`ingot.market_risk.xva_sensitivity.reprice_xva_sensitivities` is the pure
finite-difference layer for XVA component sensitivities. Its callback must
return one complete scenario valuation per market factor state, including
rebuilt calibration, pathwise marks, and the source-configured collateral and
closeout result. The module does not substitute frozen base exposure for a
scenario valuation and does not implement a second closeout engine.

Every valuation declares the common draw identity and ordered path IDs. The
module rejects a state when either changes, when its reporting currency or
entity/component coverage changes, or when an explicitly absent component
becomes present (or vice versa). Bumped market and model states can differ;
the random draw lineage and report layout cannot.

The result contains one base/delta/gamma value per entity, component and
resolved factor, plus the ordered state valuations. Delta follows each
resolved ORE shift scheme and is scaled to its target shift. Gamma is emitted
only when requested. Factor quote/node binding remains in the existing risk
factor adapter, while par conversion remains in
`ingot.sensitivity.par_conversion`.

The public ORE XML dispatcher now recognizes the classic source
`xvaSensitivity` analytic even when standalone `xva` is inactive and uses its
own source-built XVA base. Its bounded source adapter evaluates the supported
credit and market-factor states through the existing source valuation path;
it does not route through the generic callback above or imply NoLag support.
The MPOR closeout producer remains a separate calculation path. Broader
scenario-repriced XVA still requires a complete source-state valuation on
common ordered paths, and arbitrary MPOR/CSA state combinations remain
unsupported.

## Credit-only CDS par conversion

A classic XML `parSensitivity=Y` request can use a CDS helper discount curve
without asking for any raw rate sensitivity. For the supported spreaded
market, the unshifted helper takes the configured CDS currency's initial
**pricing** discount curve. That currency and its curve grid must be in the
XVA sensitivity market. This supplies a pricing dependency, not an added
risk axis. The exposure simulation and non-par XVA reports retain their own
existing market roles.

The native comparison uses two credit pillars and keeps credit references
shared between pricing and simulation. Rebinding only pricing discount
moves the helper rates and CDS par deltas while leaving zero-space CVA
unchanged. Rebinding only simulation discount moves zero-space CVA but does
not move the helper rates. An independent GBP-denominated helper and shared
GBP hazard case checks the same behavior without USD helper assumptions.

Helper-only par conversion supports absolute forward shifts only. Relative,
backward and central requests fail closed for par, without changing existing
zero-only requests. On this route, `outputJacobi=Y` alone does not enable par
conversion or publish a matrix, matching native ORE.

A missing helper curve or grid fails closed. Split-credit par conversion,
explicit named index discounting for CDS helpers, and non-spreaded
helper-only discounts remain outside this scope. The native scenario par-rate
side report is used as an independent oracle, not claimed as an INGOT output.
