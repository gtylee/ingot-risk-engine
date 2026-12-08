# Raw MarketRisk CDS and index CDS node scope

The original ORE `ore_sensi.xml` selects the mixed `portfolio_parsensi.xml`
portfolio. Two actual credit trades are supported here: the single-name
running/upfront CDS and the linear index CDS using the configured
`MidPointIndexCdsEngine` with underlying constituent curves. The bond in this
portfolio is commented out; bonds in the alternate portfolio, synthetic CDO
tranches, CDS index options and full credit par conversion remain explicit
coverage gaps.

The adapter consumes the original selected portfolio, pricing engines,
market role, hazard quote curves, recovery and simulation/sensitivity
configuration. The original CDS credit quote currency is the credit curve's
source identity, not necessarily the coupon currency. An absent source trade
date remains null in QuantLib, which is significant for the accrual rebate.
The final standard ACT/360 CDS coupon includes the last accrual day.

SimMarket credit curves are reconstructed from source probabilities by
log-linear interpolation, represented exactly by backward-flat interval
hazards. Native SurvivalProbability risk actually bumps the **averaged
hazard** `-log(survival)/time`: the factor does not add to survival directly.
Where par pillar alignment is enabled, the discount grid uses the
configured OIS helpers' actual latest relevant dates, and the default
curve grid uses the configured CDS helper's adjusted maturity. Node shocks
reprice each trade with the selected source curve, rates, settlements and
constituent notionals; there is no use of native output in the valuation.

## Fresh independent evidence

A raw-only native ORE diagnostic build (pinned source
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, executable SHA-256
`ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`)
ran the original market and sensitivity configuration restricted to the two
unmodified source CDS trades in 3.46s. The actual mixed original raw-source
adapter computed those same trades without reading native outputs.

| Trade | Ordinary NPV (native) | INGOT | Simulation base (native report) | INGOT |
|---|---:|---:|---:|---:|
| CDS | -7687.966303 | -7687.966303146609 | -7681.64 | -7681.636586459192 |
| INDEX_CDS | 9.556999 | 9.556998607464 | 9.62 | 9.618665455618 |

All 69 native non-par sensitivity rows match at published cents, including
all 27 nonzero reported constituent CDS node risks, and the reported rate
cross-gammas. There are no missing or extra material rows at the original
source threshold of 0.000001. Maximum absolute deviation against rounded
native delta/gamma columns is 0.004887/0.003045. The typed repricing includes
all 33 constituent nodes and all 16 discount nodes per trade, including
nodes whose sensitivity is legitimately zero.

Selected native output digests (these outputs are not checked in or consumed
by runtime):

* `npv.csv`: `0a715b3e95e04231245e282a0a0dca1196b6ebf0e40a8389157bae236496984b`
* `sensitivity.csv`: `a211156681c580ca84f466acb88f5c08e3c5da3e14c69b4edfa354d7bab324b1`

The original CDS par conversion also depends on the configured USD discount
market despite the EUR payoff. A currency-neutral cross-currency par helper
Jacobian is required before the credit par report is complete. Ordinary and
zero/node risk results are not evidence that this aggregate par conversion
has been reconciled.

The source fixture retains the original MarketRisk XML. Its four shared
Examples/Input files are already checked in under the separately pinned MPOR
fixture and are byte-identical to native inputs.
