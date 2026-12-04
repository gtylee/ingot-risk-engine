# ORE-format report contracts

These serializers accept explicit computed rows. They do not calculate curves,
exposures, or XVA. All rows carry reporting currency as typed metadata; the
historical ORE CSV headers themselves do not include a currency column.

The contracts follow Engine `bf423b2bf` `OREAnalytics/orea/app/reportwriter.cpp`
and the pinned historical expected outputs in `Examples/Academy/TA002_IR_Swap`
and `Examples/AmericanMonteCarlo/ExpectedOutput/classic`, plus the netting
exposure in `Examples/ExposureWithCollateral/ExpectedOutput/closeout_ddv`.

- Curves: `#Tenor,Date,<configured curves>` with ISO dates and positive,
  dimensionless discount factors. The caller supplies curve column order and
  complete values for every grid row.
- Trade exposure: `#TradeId,Date,Time,EPE,ENE,AllocatedEPE,AllocatedENE,PFE,
  BaselEE,BaselEEE,TimeWeightedBaselEPE,TimeWeightedBaselEEPE`. Netting exposure
  uses `#NettingSet` and includes `ExpectedCollateral`. Times are years as
  computed upstream, printed to six decimals. EPE and ENE are nonnegative
  magnitudes; expected collateral may be signed. A t0 row is required per key,
  followed by increasing dates and times bounded by the declared maturity.
- XVA: the exact 22 columns from `writeXVA`, with netting rows preceding trade
  rows. CVA and DVA are nonnegative magnitudes, while funding and collateral
  adjustments retain their supplied signs. Trade-only unavailable fields are
  represented as `#N/A`; missing required analytics fail closed. Numeric XVA
  columns use two decimals.

The serializers never fill absent calculations with zero. Unsupported or
missing metrics, duplicate keys, invalid dates, currency mismatches, and
incorrect row shapes raise `ValueError`.
