# SensiSmile swaption native reconciliation

The business objective is to distinguish the effect of an ATM normal-vol
move from a change at one expiry/underlying-term/strike-spread node. The
option must keep its contractual forward and strike; a change in the smile
coordinate must not be mistaken for a change in the payoff.

The source is the staged, unmodified MarketRisk SensiSmile case, with the
native ORE executable built at Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. The evidence below was collected
on 10 December 2026, through the dedicated source swaption risk adapter (not
through a complete mixed-product INGOT CLI).

## Source conventions

- `curveconfig.xml` selects a normal `Dimension=Smile` cube with flat
  extrapolation, option tenors 6M, 1Y, 10Y, swap tenors 2Y, 5Y, and strike
  spreads −0.02, −0.01, 0.01, 0.02. ORE inserts the ATM spread 0.
- The `SWAPTION/RATE_NVOL` quotes are absolute normal volatility levels.
  The source cube stores their difference from the ATM matrix volatility
  (`OREData/ored/marketdata/genericyieldvolcurve.cpp`).
- `SwaptionVolCube2` interpolates smile spreads bilinearly in option time and
  swap length and linearly in strike spread; the surface clocks use adjusted
  `optionDateFromTenor` dates and tenor-months divided by 12. The smile
  centre is the configured short/long swap index fixing, not the
  contractual forward swap rate.
- For full-surface relative sensitivity shifts of 0.01, ORE samples the
  simulation expiry/term/strike grid, shocks the selected node, rebuilds the
  cube, and values on that surface. Sensitivity hat clocks use unadjusted
  A365 dates; the linear factor index is
  `expiry * term_count * strike_count + term * strike_count + strike`.
  The rebuilt cube uses the initial market smile centre in rate scenarios.
- For ATM-only simulation over a source cube,
  `SwaptionVolatilityConstantSpread` shocks the ATM plane while retaining
  the initial cube's strike spread. In this contract the initial spread is
  0.000346142209 (cube vol 0.008182931769 minus ATM vol 0.007836789560).

For the 19Y EUR underlying the selected index fixing is
0.012012506333030982; the contractual forward is 0.012008534263 and the
strike is 0.01. The underlying leg PVs were independently reconciled
(fixed: EUR 1,781,903.373507; floating payer: −EUR 2,139,804.771462) before
correcting the smile and clock conventions.

## Native results

Both staged native XML entrypoints, `ore_sensismile_atm.xml` and
`ore_sensismile_surface.xml`, completed from disposable raw-input copies.
Candidate comparisons through the source adapter after the corrections:

| Metric | Candidate | Native ORE |
| --- | ---: | ---: |
| Full-surface pricing NPV (EUR) | 418,059.295912 | 418,059.295912 |
| Full-surface sensitivity base (EUR) | 417,384.56 (report precision) | 417,384.56 |
| Full-surface 1Y/10Y/−1% delta (EUR) | 1,287.391494 | 1,287.39 |
| Full-surface 1Y/10Y/−1% gamma (EUR) | 0.169540 | 0.17 |
| ATM-only sensitivity base (EUR) | 417,384.555459 | 417,384.56 |
| ATM-only 1Y/10Y ATM delta / gamma (EUR) | 5,245.67 / 2.81 | 5,245.67 / 2.81 |

The strict focused regression is
[`test_market_risk_swaptions.py`](../tests/unit/sensitivity/test_market_risk_swaptions.py).
Local evidence files were generated under
`/tmp/ingot-nextfx-smile-native-1210/Examples/MarketRisk/Output/SensiSmile`;
these are scratch receipts, not repository dependencies.

Earlier implementations scaled an already interpolated contract volatility
instead of rebuilding the shifted grid, used the contractual forward as
smile centre, and used incorrect interpolation clocks. This explained the
previous EUR 52.374949 outright NPV residual and EUR 3.32 delta residual at
1Y/10Y/−1%. The current calculation resolves the native inputs rather than
fitting tolerances or adding a price correction.

## Combined dispatcher boundary

The original SensiSmile portfolio also contains equity options. The result
above validates the dedicated swaption adapter, not every requested
SensiSmile product or full combined CLI. The combined dispatcher still
requires an aligned source rate/FX state with its actual configured
dependencies; the option-only combined dispatch remains a
[deferred proposal](market-risk-option-only-dispatch-contract.md).

A separate disposable copy of public `ore_sensi.xml`/its portfolio selected
rates and FX families (Swap, Swaption, CapFloor, FxForward, FxOption) and
excluded two CPI/YY swaps whose helper dependencies are not represented.
Native ORE completed the requested analytics. The candidate public CLI
returned 15/16 trade rows with 205 raw axes and 188 par axes; the remaining
trade lacks the USD-SIFMA source simulation index. This demonstrates the
composed rates/FX scope, not full source acceptance. A separate generic
public `ore_sensi.xml` CLI publication regression passed.

## FX BFRR raw-source gap

The Products source contains duplicate same-date EUR/USD spot quotes.
The parser now follows ORE tokenization (comma, semicolon, tab and
whitespace separators) and retains the first quote for each date/name,
including the kept/skipped line and value provenance. The selected spot is
1.03181717 (line 41186), not the later 1.02615295 (line 49179).

The ordinary BFRR FX option native oracle NPV is 128,544.278579 USD, but
candidate raw-market construction still needs source curve recipes including
IborFallback, FX Forward and special overnight deposit formats. The NOK
IMM_FRA identifier is valid native data used to build NOK-NIBOR-6M. Do not
skip the quote or replace the required curves with flat approximations.
Strike-aware FX smile and isolated RR/BF mutation evidence is documented
in [FX BFRR surface adapter](fx-bfrr-surface-adapter.md); full raw-source
option NPV parity is **open**.
