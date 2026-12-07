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

The existing symmetric MPOR kernel cannot yet be used as a source-faithful
consumer for this CSA. The source selects pathwise `EUR-EONIA` remuneration,
while that kernel accepts one flat scalar rate. The adapter reports this
specific mismatch instead of substituting zero or an average rate. It produces
the raw and deflated cubes needed for the next pathwise-index ledger slice.
