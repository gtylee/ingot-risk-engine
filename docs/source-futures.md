# Source-driven calibration futures

The generic single-pillar curve builder (including the selected raw exposure
curve closure) resolves futures from the chosen yield-curve segment and its
`Future` convention. Raw market prices are in futures price points; prices
above 100 are valid negative-rate quotes.

| Instrument | Source convention and dates | Repricing |
|---|---|---|
| Money-market future | Selected term index, IMM or second Thursday contract start, actual index maturity | Simple forward over the index accrual period |
| Overnight-index future | Selected overnight index; IMM or first day of month, calendar-adjusted contract geometry; averaging or compounding | Realized historical index observations and projected daily simple rates for averaging, or realized daily product and forward discount ratio for compounding |

Expired instruments are dropped using ORE's actual date conditions. A
contract already underway requires every historical fixing before the
valuation date from the selected source fixing file. Ambient QuantLib index
history is not a source: the builder temporarily installs exactly the
required raw history for the helper, then restores the original history.
A supplied valuation-date fixing is not used for calibration, consistent
with the native source tests. The source receipt includes the fixing-file
digest; the selected snapshot verifies it before building. The monetary
benchmark cashflow ledger comprises native-style synthetic price/implied
price coupon and principal flows, not contractual futures settlement flows.

All helpers are independently repriced from their frozen curve nodes, and
source pillars, quotes, expiry and curve economics are preserved. Unsupported
external projection assignments, mismatched index/quote identity, global
multi-pillar bootstrap and missing historical observations fail closed.
Overnight futures require the native `LastRelevantPillarDate` choice; the
pinned ORE build itself reports that an explicit maturity pillar has no
single usable pillar and requires global bootstrap.

## Independent native check

Opt-in `tests/integration/test_native_source_futures.py` runs four isolated
raw-only source variants through the pinned native ORE executable, independently
of INGOT. Cases include:

- Partly realized monthly averaging with a different configured contract
  calendar, a skipped expired price, source past fixings, an intentionally
  conflicting source as-of observation, and negative forward rates.
- Partly realized monthly compounding followed by native OIS helpers.
- Compounded IMM overnight contracts.
- Term futures on the second Thursday with an expired quote and a price
  above 100.

The test compares exact selected pillar-date and calibration-ledger keys,
curve discounts to the native eight-decimal reporting precision, every
ledger pay/accrual date, flow amount and discount factor, and accrued amounts.
The generic market, direct typed helper and raw exposure closure must use
the same curve within 1e-12 at all selected pillars. Native output is used
only by the opt-in test, never as runtime input.
