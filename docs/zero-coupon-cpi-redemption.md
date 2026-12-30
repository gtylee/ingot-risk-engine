# Bounded fixed/CPI redemption swap pricing

Port of the unique earlier PR #85 (cf16cce9, 6b8e69d2) product
and ordinary report path onto the current source adapters and CLI
bundle. The supported source has a compounded, full-notional
ZeroCouponFixed first leg and a full indexed CPI second-leg
final exchange, opposing payer flags, equal notionals/currency,
one fixed zero-rule schedule and one CPI payment date. It uses the
declared ORE YearCounter (rounded Actual/Actual ISDA), CPI observation
lag and interpolation, source discount and inflation curves, and
the explicit selected local/base FX quote.

No additional-results, past-flow, sensitivity, simulation or XVA
parity is claimed for this redemption product. The ordinary NPV/cashflow
partition of a larger MarketRisk request can include these two rows;
unsupported sensitivity stays explicit. Term CPI/YoY-plus-floating
products keep their original pricing and risk adapters.

The entrypoint, portfolio and selected raw configuration, convention,
market, fixing and engine files are bound by exact bytes. The selected
Setup inputPath wins over same-named files beside the entrypoint.
Missing base fixings, source mutation, unrepresented calendar/fixing
controls, duplicate IDs/fields and reversed/unsupported leg layouts
are refused. The dedicated ordinary CLI fails closed before replacing
an existing report generation. Cross-currency *nominal bootstrap*
dependencies are deliberately unverified; local-to-base reporting FX
is separate from those dependencies.

## Compact native source witness

The fixture under tests/fixtures/zero_coupon_cpi is the exact earlier
PR's selected source trade and ORE market observations trimmed to its
required dependency slice: EUR-EONIA nominal curve, EUHICPXT ZC
inflation curve, three conventions, 50 selected quote rows including
GBP/EUR spot, the Swap discounting engine, and the four original
fixing controls. No full duplicate market dump is checked in.
The source originally came from pinned ORE bf423b2, Exposure example
and the earlier PR's selected trade/control variants. Unit assertions
retain the original native values: fixed redemption €-12,616,174.3237,
present-base CPI redemption €12,616,174.3237, altered-base CPI redemption
€12,736,442.9064 and NPV €121,269.508348. An unrelated fixing leaves both
rows unchanged; omitting the required base month refuses pricing.

Current focused run included 121 tests across redemption, CPI/YoY,
inflation bond, FRA publication, native boolean controls and
source CPI calibration using the verified staged source corpus.

The clean port atop release-preparation revision 4d5bcefd preserves
the canonical #87 sensitivity switch binding; 96 focused redemption/boolean
tests passed on that combined source, and the architecture gate passed
with zero findings. The installed release wheel and fresh pinned ORE
both completed the present and altered-base redemption cases.
Both reports have the same keyed rows and string fields, within the
field-level tolerances declared in the native test (NPV 1.1e-6,
PV 3e-7, fixing value 1.1e-9, Amount 0.000101).
The altered NPV displayed €121,269.508348 and £110,134.872716.
For the missing base fixation ORE produced no valid payment-flow rows;
Ingot refused and preserved the previous NPV, cashflow and manifest
bytes. The separate existing native CPI/YoY source pricing and direct
risk regression also passed. All three native tests passed in 26.68s.
