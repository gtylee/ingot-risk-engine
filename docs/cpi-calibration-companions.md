# CPI calibration companions

For source-selected zero-coupon inflation curves in the heterogeneous
Exposure CLI route, INGOT can show both how the curves were calibrated and
what the calibration instruments pay. These are separate from the CPI levels
in `curves.csv`.

- `todaysmarketcalibration_cpi_scoped.csv` contains the curve's base date and
  CPI, then each helper's source quote, pillar time, zero rate and CPI level.
- `todaysmarketcalibration_cashflows_cpi_scoped.csv` shows its fixed-interest
  and indexed maturity exchanges, market observation, payment date, and
  present value using the explicitly configured nominal curve.
- The manifest records each scoped file's coverage separately. A missing
  historical fixing leaves the affected object unsupported. Helper capture
  can fail without withholding successfully computed CPI levels or details.

The reports use the native ORE schemas. INGOT records the actual QuantLib
bootstrap's helper geometry and observations while the selected fixings are
in scope. It does not calibrate a second time to produce these files.

On the verified mixed rates/FX input, all 392 CPI detail rows match native ORE
as displayed. The 184 CPI helper rows match schema, date, currency, flow
type, fixing and discount; the largest monetary difference is below
0.00000002 in local currency. The selected alternative configuration and
independent CPI quote, nominal-rate and fixing changes were also checked.

These scoped companion files do not complete either full native calibration
report. The existing rates files are unchanged; other market-object families
remain outside this slice.
