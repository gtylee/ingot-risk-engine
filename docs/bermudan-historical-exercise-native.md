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
10-business-day TARGET payment rule; the physical trade has no cash price.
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

## INGOT source valuation and closeout

The newer [paired ORE XML test](../tests/integration/novel_multicurrency/test_historically_exercised_bermudan.py)
runs both executables on unchanged copies of the same raw inputs. The quote
date is February 5, 2016. The historical notification is February 4; the
matched contractual exercise is February 10. The cash price of EUR 125,000
settles on February 18 (ten TARGET business days from the notification).
The historical physical trade excludes whole coupons starting before the
matched exercise; its EUR 1,100 exercise fee settles on February 24 (ten
TARGET business days from the matched exercise). Trades already paid or
paying on the valuation date have no residual cash mark. No trade reruns
the option exercise decision.

The test compares ordinary NPV, maturity, signed settlement and surviving
coupon rows, and the stored scenario cube with fresh native ORE where both
implementations use the same economics. An outstanding short premium
is an intentional exception: INGOT includes the EUR 250 premium once in
its economics. In this pinned ORE build the historical branch adds the
reporting leg to the swap and also prices the separate premium instrument.
The test reproduces the resulting extra premium PV, rather than weakening
tolerances or claiming parity for it.

The public source XML test uses the observation exercise route with
`npv`, `cashflow`, `simulation` and inactive unilateral `xva`, with
`additionalResults=N`.
A separate typed cash-only closeout binding accepts one wholly represented
net of recorded cash Bermudans and sends its raw ex-payment marks and signed
payments into the existing CSA kernel. The test gives it a February 8–18
window: two opposite settlements cancel; the prior EUR 250 receipt enters
once with the supplied payment-to-closeout numeraire ratio. A mixture that
would drop a physical coupon or another product's payment is rejected.

The public CLI also supports **ActualDate / NoLag / BothPay** for complete
cash-only recorded Bermudan portfolios under base-currency, bilateral
cash CSAs. The same raw files run in both engines, including the CSA. A
EUR 25,000 receive threshold leaves positive residual exposure: the
long fixture matches native netting CVA of EUR 1.23 and first observed
collateral of EUR 100,009.32. An equal and opposite short cancels the
position and its collateral requirement. Native depth zero is deflated
at default; depth one is the raw ex-payment mark at closeout. The
active replay divides depth one by the **default** numeraire and
applies the source collateral account. Because both sides pay in
this convention, no gap settlement or premium is added to the
ex-payment mark.

A separate **recorded physical delivery** fixture uses the same active
CSA and MPOR convention. The May 6–13 closeout interval crosses a fixed
coupon, a floating coupon and a EUR 1,100 exercise fee, all paid May 10.
The signed ledger takes the realised coupon amounts from the same pricing
pass and requires an exact fixing row and a later fixing update before
payment. Native ActualDate applies fixing updates on auxiliary closeout
dates, not just default dates. Two grids test May 13 as both a closeout-only
date and a reported date. The latter lets the test independently reconstruct
both floating coupons using the native next-update rates. Both grids match
the native raw and net cubes, collateral, ordinary flows and nonzero CVA.

Credit-role selection is separately checked with three otherwise identical
native/INGOT runs: shared roles, pricing-only alternate credit, and
simulation-only alternate credit (a 2% hazard for the counterparty). Recorded
cash CVA is EUR 1.23 for shared and pricing-only, and EUR 2.47 for
simulation-only; the physical coupon-and-fee case is EUR 123.93 and EUR
247.13, respectively. In both cases NPV, signed payments, raw/net marks and
collateral are unchanged across role selections, and INGOT matches native
printed CVA in all three arms. The exercise XVA route therefore binds credit
to the selected simulation role; it does not fall back to pricing credit when
that role lacks a default-curve mapping, and fails closed instead.

A bounded mixed-net check now pairs one recorded cash-settled and one recorded
physical Bermudan in the same complete active `CPTY_A` base-currency cash CSA.
On the 1W ActualDate / NoLag / BothPay 8-path seed-271 case, native and INGOT
reports agree byte for byte, including EUR 123.99 net CVA. The six uniquely
identified signed ledger payments are one EUR +125,000 cash settlement, two
fixed coupons, two floating coupons and one EUR +1,100 exercise fee. The
Feb 12 closeout mark is zero for the cash trade after its Feb 18 payment.
For the physical trade, the May 6–13 closeout mark includes only flows
remaining after the May 10 coupons and fee. A reversed cash
settlement also reconciles on the alternate grid without the May 13 fixing
publication. An omitted required fixing, an incomplete net or a non-exercise
trade remains explicitly rejected. This is not general mixed-product CSA
support.

Active coverage includes the bounded single-net cash/physical Bermudan case
described above, not future exercise, a net that also includes another
product, a mixture of active and inactive legal nets, missing fixing
observations for physical coupons, or other closeout conventions. The
separate economic ledger test and the known native historical premium
discrepancy still apply.

Pricing-only XML without the
simulation route, mid-coupon recorded exercise, other historical cash-fee
structures, structured or cross-currency premiums, market sensitivity and
other exercise styles are not covered by this slice.

Run the paired check on QuantLib 1.44:

```sh
INGOT_NATIVE_ORACLE=1 \
INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine \
INGOT_ORE_EXECUTABLE=/path/to/Engine/build/apple-make-relwithdebinfo-arm64/App/ore \
pytest -q tests/integration/novel_multicurrency/test_historically_exercised_bermudan.py
```
