# Original CCS LGM marks checkpoint

The calibrated nine-factor path generator now supplies a source-bound LGM path
identity and the original CCS adapter supplies deterministic as-of NPVs and a
signed coupon/principal ledger. `build_original_exposure_ccs_lgm_marks_checkpoint`
joins those results only after checking the selected factor order, source hashes,
clock, initial states and normalized numeraires. Reset notionals and historical
fixings are represented in the deterministic source ledger.

This is not a pathwise mark cube. The original `simulation_ccs.xml` selects the
LGM measure. In the pinned QuantExt `LinearGaussMarkovModel::numeraire`, the LGM
branch uses the LGM numeraire formula, while the bank-account branch uses
`bankAccountNumeraire`; `CrossAssetStateProcess` also applies different drifts
and auxiliary-state dynamics for the bank-account measure. The current source
CCS path-pricing contract accepts `DomesticGaussianPaths`, whose identity must
be `DOMESTIC_BANK_ACCOUNT`. Converting the LGM paths by changing only the
measure label would therefore give incorrect CCS marks and closeout deflation.

The next required capability is an LGM-measure CCS conditional-pricing contract
and matching raw-mark/numeraire input for exposure aggregation, or a separately
validated simulation under the selected ORE measure with all auxiliary states.
Until then this checkpoint contains only as-of deterministic NPVs and cashflow
state. It produces no scenario marks, cube, netting, collateral, credit, CVA or
DVA and is not an ORE XVA acceptance result.
