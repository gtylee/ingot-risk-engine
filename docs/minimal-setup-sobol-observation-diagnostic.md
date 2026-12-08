# Original-grid MinimalSetup EUR observation diagnostic

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`run_minimal_setup_sobol_observation` uses the unchanged original
`simulation.xml`: 81 six-month observations, ACT/360 model time,
`SobolBrownianBridge`, `Steps`, `JoeKuoD7`, seed 42, and three process factors
ordered EUR IR, GBP IR, GBP/EUR FX. It evolves only the first EUR LGM factor
with the source `proRata` fitted volatility. The 50-path run is a prefix of
the original 1,000-path stream. Neither run adds a Brownian step for a
contractual fixing or payment date.

ORE's `FixingManager::applyFixings` fills required fixings in an interval
from the index fixing observed at the later valuation date. This diagnostic
uses that rule for the original EUR swap and reports 40 backfilled coupons.
Payments between observations are placed in the next observation bucket for
the diagnostic ledger. Its swap marks are ex-dividend at observation dates.
The conditional curve is calculated directly from the source ACT/360 curve
and EUR LGM bond formula; the full ORE scenario market's sampled-tenor curve
reconstruction is not implemented here. The exposure profile and endpoint
CVA/DVA use raw CPTY_A/BANK credit and one EUR numeraire deflation.

On the pinned inputs and QuantLib 1.44, the two runs produced:

| Paths | Time-zero NPV | CVA | DVA |
| ---: | ---: | ---: | ---: |
| 50 | 1,335.21417664435 | 19,747.88463912914 | 24,612.80065337071 |
| 1,000 | 1,335.21417664435 | 20,163.53565442509 | 24,811.45222250587 |

The original native cube and XVA outputs are unavailable to this runtime.
These figures are therefore source-bound diagnostics, not numerical native
parity. In particular, the original joint cross-asset state process, GBP/FX
market, sampled-tenor scenario curve interpolation, and native closeout
integration remain outside this route. The stream identity, model and curve
fingerprints, and exact observation times are carried with each result.
