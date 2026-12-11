# Bermudan historical exercise native acceptance

This checkpoint exercises ORE's recorded exercise (`ExerciseData`) after the
exercise date but before a delayed cash settlement. It keeps typed event
binding in `lifecycle` separate from the observation and exercise valuation
policy.

The opt-in acceptance at
[`tests/integration/test_bermudan_historical_exercise_native.py`](../tests/integration/test_bermudan_historical_exercise_native.py)
copies the pinned ORE `Examples/Input` and `Examples/Exposure/Input` trees to a
temporary directory. It changes only that copy: as-of remains the source
quote date, `2016-02-05`; the two source Bermudan exercise schedules move to
`2016-02-04` through `2020-02-04`, their underlying schedules run from
`2016-03-01` to `2026-03-01`, and both records say the first opportunity was
exercised on `2016-02-04`. The cash trade has source `Price=125000` and a
10-calendar-day TARGET payment rule; the physical trade has no cash price.
Only the ordinary NPV and cashflow reports are enabled. The Engine checkout is
read-only for this procedure.

## Native results

Ran ORE 1.8.15.0 from the local Engine checkout at
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. Executable SHA-256:
`4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`.
The transformed portfolio SHA-256 was
`ef6d89a2bc106bb19706a9a1da2ce6bf12e4be13f5c48266829e2caed5606aee`.

| Trade | Native NPV | Native flows | Native maturity |
| --- | ---: | --- | --- |
| `BermudanSwaptionCash` | EUR 125,005.294622 | One EUR +125,000.0000 payment on 2016-02-18; PV EUR 125,005.2946220106 | 2016-02-18 |
| `BermudanSwaptionPhysical` | EUR 1,415,277.912377 | 50 surviving underlying flows; PV sum EUR 1,415,277.912376736 | 2026-03-02 |

The typed adapter resolves the same cash record to payment date 2016-02-18.
The lifecycle replay retains it at the 2016-02-05 as-of observation and moves
it to the paid ledger on February 18. Cash amount, payment date, currency and
netting set match the ORE cashflow row exactly. ORE's cash NPV and its
cashflow PV agree to the six decimals printed in `npv.csv`; the obligation's
amount times the printed discount factor agrees at the report's precision.
For physical exercise, history resolves without a cash amount or cash
settlement obligation. ORE retains the underlying's 50 post-exercise flows;
the NPV report maturity exactly equals their final payment date, and the NPV
equals their summed PV at the six decimals printed by ORE.

The opt-in acceptance body passed against a fresh native run. This Mac had no
`pytest` installation in the QuantLib-enabled interpreter, so the body was
invoked directly with a temporary decorator stub; the `pytest` runner command
below remains the ordinary reproduction path in a test-enabled environment.
Reproduce it with:

```sh
INGOT_HISTORICAL_EXERCISE_NATIVE=1 \
INGOT_HISTORICAL_EXERCISE_EXAMPLES=/path/to/Engine/Examples \
INGOT_ORE_EXECUTABLE=/path/to/Engine/build/apple-make-relwithdebinfo-arm64/App/ore \
pytest -q tests/integration/test_bermudan_historical_exercise_native.py
```

## Scope limit

This proves the native source cash-payment record and its typed lifecycle
replay, plus native physical exercise's remaining-flow maturity. It does not
claim a full cross-engine physical Bermudan NPV/cashflow parity. INGOT's
generic raw report CLI rejects `Swaption` in its NPV/cashflow lane. The
separate observation-exercise valuation route was also unavailable in this
Mac environment: its QuantLib 1.43 Python binding rejects the lane's
`SwaptionVolatilityMatrix` call signature; a process-local compatibility shim
then reached an unavailable selected ORE swap-index discount curve. No
valuation policy, exercise decision or source trade economics were changed to
work around those environment/source-market limits. The test does not add
expired or pending premiums, since no premium obligation was established for
this exercised source trade.
