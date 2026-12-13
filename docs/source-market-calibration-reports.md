# Source-bound today's-market yield calibration and helper cashflows

For the supported original Exposure rates/FX and MPOR CLI routes and the
CurveBuilding scoped report adapter, INGOT emits:

- `todaysmarketcalibration_rates_scoped.csv` — native calibration columns
  (`MarketObjectType`, object ID, result IDs/keys and types) for each supported
  default-configuration rate yield curve.
- `todaysmarketcalibration_cashflows_rates_scoped.csv` — actual source helper
  instrument cashflows, retaining the native column names, currency conversions,
  signed legs, fixing dates/values, amounts and discounted PVs.
- `todaysmarketcalibration_coverage.json` — raw-source file hashes, individual
  yield object status, helper quote/ledger identities and explicit excluded
  market object families.

The native companion filenames are reserved for complete source requests.
Inflation, commodity, equity-dividend and volatility calibration maps are not
invented from rate-only data. Their configured presence keeps the original
request incomplete. The ordinary CLI receipt owns the diagnostic files
transactionally along with other computed reports; MPOR lineage remains bound
to its original cube and aggregation-data hashes.

The adapter resolves the default-market discount, named yield and index
mappings in native source order. A curve reached twice is emitted once, with
the first associated index supplying the forward rate only if the curve was
not already emitted as a discount or named yield. Zero-rate and discount
values use the actual curve clock and native helper pillars. Helper-free
direct-zero/spread curves use the native default report tenors. Existing
source-derived calibration builders optionally capture their live helper
legs, including vanilla deposits/FRA/OIS/swaps, cross-currency FX-forward
and basis helpers, compounded tenor basis, two-swap tenor basis and SIFMA.
The bounded legacy special resettable cross-currency/compounded-tenor
recipes remain explicitly validated against their raw source configuration;
reporting does not introduce replacement pricing models.

Independent fresh native ORE comparisons on the original 2016-02-05
Exposure rate/FX cases found 24/24 selected rates yield objects (2,694
metadata rows; every numeric value at report precision, ignoring signed
zero), and 19,027/19,027 yield-helper cashflow rows. All row identities,
schema, nonnumeric fields and order match. The largest absolute monetary
residual was about 2.0e-7, on notionals of one million or larger. Native
inflation/volatility/commodity/equity companion rows remain outside the
scoped report.

## Scoped volatility companion

On the ordinary linear Exposure simulation route, INGOT can also publish
`todaysmarketcalibration_volatility_scoped.csv` with the native detail columns,
and `todaysmarketcalibration_volatility_coverage.json` with per-object status
and source receipts. These files do not replace the existing scoped yield
files or make the full market calibration request complete.

This companion builds only the surfaces demanded by the selected model
calibration and simulation configuration. For example, a simulation can
request a cap/floor surface with `Simulate=false` even when its portfolio
contains no caps. The scope covers the validated direct ATM swaption
matrices, normal term cap/floor stripping and ATM FX volatility with implicit
ORE conventions. Different roles may select different physical surfaces;
aliases of the same physical surface are reported once.

There are no volatility helper cashflow rows. The empty diagnostic grid
produces the native `isArbitrageFree=true` field; it is **not** an
arbitrage test result. Requested diagnostic grids, an FX volatility
configuration with only one curve link, and unsupported surface variants are
identified as blockers rather than filled with synthetic values. A validated
ATM FX surface with neither explicit curve link is a different case: ORE
builds the surface without reporting calibration metadata for it. The
coverage records that native absence separately.
