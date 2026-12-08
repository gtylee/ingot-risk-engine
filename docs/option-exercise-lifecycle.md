# ORE option exercise lifecycle input contract

`resolve_ore_exercise_terms` resolves a bounded set of ORE `OptionData` fields
into immutable typed exercise, notice, fee, and settlement terms. It is an
input contract only: it does not build an underlying trade, price exercise,
apply exercise history, or claim ORE valuation parity.

## Pinned source and coverage

The mapping is checked against native ORE revision
`bf423b2bfe863914618ff8062a28c58038a0d0ab`:

- `OREData/ored/portfolio/optiondata.cpp:32-92` reads the style, date/schedule,
  notice, fee, payment, exercise-history, settlement-data, and default fields.
- `OREData/ored/portfolio/optiondata.cpp:162-270` sorts exercise dates, derives
  notice dates, enforces two American endpoints, applies the first-date
  `today + 1` clamp, and maps European/Bermudan/American exercise.
- `OREData/ored/portfolio/optiondata.cpp:306-418` schedules fees, converts
  percentage fees using the next coupon notional, restricts American exercise
  to one fee, and settles American fees relative to notice time.
- `OREData/ored/portfolio/swaption.cpp:61-66` defaults physical settlement to
  `PhysicalOTC` and cash settlement to `ParYieldCurve`.
- `OREData/ored/utilities/parsers.cpp:443-473` defines `Cash`/`C`,
  `Physical`/`P`, and the four settlement method names.
- `OREData/ored/portfolio/legdata.hpp:1150-1208` defines scheduled-vector
  normalization used by the fee builder: a dated sequence begins with an
  undated base node, then date-tagged changes. This resolver preserves the raw
  fee nodes and does not expand them over underlying coupons.
- `xsd/instruments.xsd:307-372` lists the pinned `optionData` schema. It has no
  fractional exercise field; it does define exercise schedules, exercise
  history, option payment data, and cash settlement data, which this resolver
  explicitly rejects until represented.

The focused tests include byte-for-byte copies of the pinned Exposure
`Examples/Exposure/Input/portfolio_swaption.xml` and product
`Examples/Products/Example_Trades/IR_Callable_Swap_Bermudan.xml` inputs. The
Exposure XML contains ten option nodes: six European, two Bermudan, and two
American, with both cash and physical settlement. The product XML exercises a
six-date Bermudan schedule with percentage and absolute fee changes.

## Represented terms

- Contractual exercise dates are retained in sorted order. European options
  require one date, American options require two interval endpoints, and
  Bermudan options accept one or more explicit dates.
- Notice periods retain their D/W/M/Y unit and use caller-resolved calendars
  and ORE business-day conventions. Missing notice terms default to `0D`, a
  null calendar, and `Unadjusted`.
- American style defaults `MidCouponExercise` to true; other styles default it
  to false. `PayOffAtExpiry` defaults true and `AutomaticExercise` defaults
  false. The American first exercise and notice dates carry the native
  `asof + 1` clamp.
- Settlement defaults to cash. Method defaults follow native ORE:
  `ParYieldCurve` for cash and `PhysicalOTC` for physical. Explicit settlement
  aliases and all four native method names are preserved and checked for a
  compatible pairing.
- Exercise fees preserve the raw amount, `Absolute` or `Percentage` type, and
  optional effective date. Currency belongs to the trade and is deliberately
  not inferred here. Fee settlement defaults to `0D`, null calendar, and
  `Unadjusted`; Bermudan/European payment dates are derived from exercise
  dates, while American fee timing is explicitly marked relative to notice
  dates. A dated fee schedule requires an undated base then increasing dates.
- With no `PaymentData`, option payment dates default to exercise dates.

`ExerciseLifecycleTerms.exercise_fraction` is explicitly full exercise (`1`).
The pinned ORE `OptionData` has no fractional exercise field, so any
`ExerciseFraction` XML field and any nonunit typed fraction fail closed. The
contract does not model residual rights after sequential partial exercise.

## Fail-closed boundary

The resolver requires explicit `ExerciseDates` and rejects `ExerciseSchedule`
until ORE schedule rules can be represented exactly. It also rejects
`ExercisePrices`, `ExerciseData` (recorded exercise state), `PaymentData`
(custom option payment dates), and `SettlementData` (cash-settlement currency
and FX fixing). Nonempty payoff types and unknown `OptionData` children are
outside vanilla swaption exercise terms. It rejects nonfinite fees, unsupported
fee types, unresolved calendars, malformed periods, invalid styles, duplicate
dates, and American fee schedules with other than one fee.

The adapter does not decide whether dates remain alive after comparing them
with underlying coupon accrual starts, implement mid-coupon exercise, convert a
percentage fee to money using coupon notionals, select a realized exercise, or
price the option. Those behaviors require underlying cashflows and a pricing
or lifecycle engine. The returned terms therefore describe the supported
inputs; they are not a claim that those downstream behaviors are implemented.

Run the focused checks with:

```sh
PYTHONPATH=src python -m pytest -q \
  tests/unit/lifecycle/test_exercise.py \
  tests/unit/adapters/product_inputs/test_ore_exercise.py
```
