# Original Exposure European swaption report gate

`build_exposure_european_swaption_report()` prices the five European Swaption
trades in the unchanged original Exposure portfolio at 2016-02-05. It first
uses the existing market assembly to resolve the `xois_eur` pricing role and
binds the source-built `Yield/EUR/EUR1D` discount curve and
`Yield/EUR/EUR3M` projection curve. It then compiles all 154 ATM normal quotes
from the configured `EUR_SW_N` surface into a QuantLib 1.44
`SwaptionVolatilityMatrix`, preserving its flat extrapolation and interpolation
rules. Input hashes and a digest of the selected quote grid are returned.

The pricing adapter follows the pinned
`QuantExt/qle/pricingengines/blackmultilegoptionengine.cpp` algorithm. It
projects each EUR-EURIBOR-3M coupon from the resolved index curve, signs the
two swap legs using the source payer flags, computes the discount-weighted
forward and fixed strike, queries normal variance at the source exercise date
and rounded swap length, and applies the Bachelier formula. For cash settlement
it uses the source `ParYieldCurve` annuity; physical settlement uses the
discounted fixed-leg annuity. The explicit premiums are separate discounted
cashflows with the source long/short sign.

## Computed subset

| Trade | Option PV (EUR) | Premium PV (EUR) | Total NPV (EUR) |
| --- | ---: | ---: | ---: |
| EuropeanSwaptionCash | 1,054,339.09 | 0.00 | 1,054,339.09 |
| EuropeanSwaptionPhysical | 1,058,929.07 | 0.00 | 1,058,929.07 |
| EuropeanSwaptionCashPremium | 1,054,339.09 | -1,046,385.21 | 7,953.88 |
| EuropeanSwaptionPhysicalPremium | 1,058,929.07 | -1,046,385.21 | 12,543.86 |
| Swaption (short physical) | -7,381,160.94 | 0.00 | -7,381,160.94 |

The pinned historical exposure files report the first-date EPEs of EUR
1,054,076 (cash), EUR 1,058,683 (physical), EUR 7,692 (cash with premium), and
EUR 12,299 (physical with premium). The independently computed deterministic
marks are within EUR 263, EUR 246, EUR 262, and EUR 245, respectively. These
are only a cross-check against the first row of the recorded stochastic
exposure profiles; they are not deterministic NPV oracle rows or fitting
targets. No pinned `Output/swaption/npv.csv` or `flows.csv` files are present.

The returned `npv_csv`, `cashflows_csv`, and `additional_results_csv` contain
only this five-trade European subset. They are not replacements for the
requested whole-portfolio reports. The cashflow rows represent the source
underlying swap legs: all future EURIBOR coupons are projected and separately
reported; their signed discounted amounts reconcile to the underlying swap
NPV. The native additional-results shape carries the swaption trade-data map
and source Bachelier-engine values, including both `underlyingNPV` spellings.

## Explicit exclusions

The remaining trades—Bermudan and American swaptions, swaps, callable swap,
and forward swap—are listed in `unsupported_trade_ids`. Bermudan/American
exercise valuation and scenario exposure are not added. The ORE entrypoint also
requests curves (including calibration-helper rows), calibration, simulation,
and XVA analytics; these are returned as blocked analytics. The report does not
claim complete ORE parity, does not modify source inputs, and does not invoke
the native ORE executable.

The adapter follows pinned source methods `Swaption::build()` and
`Swaption::additionalData()` in `OREData/ored/portfolio/swaption.cpp`, plus
`Trade::cashflows()` and `getCashflowReportData()` in the pinned OREData
portfolio sources. It is intentionally tied to the exact input hashes listed
in the implementation and rejects altered inputs.
