# Original MarketRisk cap/floor optionlet risk

The four source cap/floor contracts use a common source-derived normal
bicubic term-volatility strip. The numerical kernel now also serves the
existing USD Exposure diagnostic, rather than duplicating its bootstrap.
The source `DiscountCurve` for stripping can differ from the pricing
discount curve; source-selected index projection and discount curves are
resolved independently. No native results enter runtime valuation.

The original EUR and USD surfaces contain 144 and 228 raw term quotes,
respectively. The index-tenor helper strips have 39 and 79 optionlet
pillars. Every quoted term helper reprices within 7e-18 unit PV. Native
`alignPillars` replaces simulation expiries by the configured shift
expiries, while retaining simulation strikes. The aligned simulated
surface is LinearFlat in fixing time and strike. Shift hats are applied
on unadjusted expiry times and source strike coordinates, separately from
the adjusted dates used for volatility interpolation.

Independent source-only ORE 1.8.15.0 selected original MarketRisk run:

| Trade | INGOT | Native | Native raw rows |
|---|---:|---:|---:|
| CAP_EUR | -7179.57 | -7179.57 | 50 |
| FLOOR_EUR | 78683.49 | 78683.49 | 59 |
| CAP_USD | -12692.72 | -12692.72 | 23 |
| FLOOR_USD | 29884.50 | 29884.50 | 28 |

All 160 native raw sensitivity rows match at the printed currency
precision for base NPV, delta, gamma and converted trade-currency values.
Thirty optionlet volatility axes per currency use semantic positive
absolute shifts. ORE's `storeShiftData` conflates flattened simulation
key indices (7 strikes) and scenario label indices (5 strikes): some
native CSV displayed shifts are zero, and others display another node's
base vol. These report-only overrides are explicit and never alter the
semantic shift or calculation. Native term-volatility par conversion is
not asserted by this raw-risk checkpoint.
