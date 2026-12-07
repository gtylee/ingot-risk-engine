# Original ORE MPOR predecessor swap marks

`ingot.adapters.scenario_inputs.ore_mpor_predecessor` builds calibrated LGM
paths from the selected raw `ore.xml`, `ore_mpor.xml`, market, curve, fixing,
simulation, and portfolio inputs. It does not load or replay the predecessor
cube or any native ORE output. Its checked input fixture is pinned to PythonORE
`e2dff507ce68d30a8f23aa067f4a7112270bf635` and ORE
`bf423b2bfe863914618ff8062a28c58038a0d0ab`.

The source basket builds and prices 55 interest-rate and 24 FX calibration
targets. On the pinned raw fixture, the largest absolute target price residual
was `3.5311198409715416e-12` for IR and `2.220446049250313e-16` for FX.
The FX solver requires a caller-supplied positive search bound because the ORE
configuration does not declare one; that bound is numerical input, not a claim
about the source model.

The full configured factor order is five rates followed by four EUR FX pairs:
`IR:EUR`, `IR:USD`, `IR:GBP`, `IR:CHF`, `IR:JPY`, `FX:USDEUR`, `FX:GBPEUR`,
`FX:CHFEUR`, and `FX:JPYEUR`. The pinned input has no EQ or COM factors. If
another source declares unsupported factor families, path generation rejects
the input instead of silently projecting them away.

The swap adapter retains each leg's source schedule, including the explicit
GBP fixed-leg first date, compiles the EUR fixed-leg `T360` day count, and reads
the selected historical Ibor fixings. Future coupons use the selected moved
projection curve. A coupon fixed between two process dates is forecast once at
the first later scenario date and reused, matching the integrated ORE
pseudo-fixing rule.

The focused regression generated a four-path prefix over 291 source dates,
then expanded it to 4,061 daily dates using the pinned flat-forward rule (the
next configured scenario point, with the final point held to the horizon).
The t0 raw and numeraire-deflated trade marks match a separate direct
discount-factor/cashflow valuation within `1e-8` currency units. One observed
run produced raw t0 marks of approximately `-1,743,092.4006` for `Swap_1`,
`1,682,932.8396` for `Swap_3`, and `1,317,437.1857` for `Swap_2`.

`build_ore_mpor_remuneration_fixing_ledger()` resolves the active CSA's
configured overnight index and selected projection curve. It uses source
history when an observation exists and otherwise projects the as-of/future
overnight fixing from the conditional LGM market at each model update date.
The typed fixing ledger carries update and fixing dates, index accrual periods,
path order, scenario identity, and source/curve fingerprint. The collateral
kernel applies the pinned next-update flat-forward rule between model dates
and daily compounds the pathwise rate using ORE's `/365` account convention.

The original predecessor diagnostic now runs the symmetric MPOR ledger using
the configured `EUR-EONIA` pathwise rates and daily projected swap marks. This
is an INGOT-generated model diagnostic, not proof of native ORE pathwise-rate
or XVA parity: no native output is consumed or compared. Receive/pay
remuneration spreads are applied by settled-balance sign; the selected source
CSA has zero spreads. Scalar callers retain the explicit flat-rate API.

Pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab` obtains the CSA
series from configured `IndexFixing` scenario data in `NettedExposureCalculator`,
populated from the configured index fixing in `ScenarioSimMarket`. Its
collateral helper selects the next grid value off-grid, then accrues to
settlements and margin dates using the calendar-day `/365` formula.
`CollateralAccount` selects receive or pay spread from the balance sign. The
zero-spread daily diagnostic follows those source rules.
