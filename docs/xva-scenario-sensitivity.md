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

The public ORE XML dispatcher and the shared MPOR closeout producer are not
part of this module. Wiring the analytic into those shared routes requires
their scenario-result contract: a complete source-state XVA valuation with
the same ordered common-draw identity. Until that contract is connected, this
module is an independently testable calculation boundary, not an end-to-end
ORE `xvaSensitivity` implementation.
