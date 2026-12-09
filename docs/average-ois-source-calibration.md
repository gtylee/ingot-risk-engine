# Native Average OIS composite calibration

An Average OIS calibration instrument has two raw quotes, the fixed swap
rate and the basis spread. These are not one interchangeable quote. The
curve fits the three-leg present-value equation

    fixed rate × fixed annuity = average overnight PV + spread × ON annuity.

The fixed and overnight schedules are independent: six-month fixed coupons
and three-month overnight coupons in the native Prime examples. Both source
quote IDs and values, the implied fixed rate and equivalent implied spread,
and the live calibration cashflows remain in the typed evidence. The native
calibration report labels this helper with the spread ID.

## Native approximation, not arithmetic averaging

QuantExt's AverageONIndexedCoupon uses the Takada projected average. For
all-forecast fixings, it computes a log-discount ratio over the observation
interval. With a cutoff, the last part is projected using the one-calendar-day
forward at the cutoff boundary, repeated across the remaining calendar days.
This differs from the arithmetic average returned by native QuantLib's
simple-average coupon, particularly near curve knots and holidays.

The resolved coupon geometry retains full business-day fixing dates and day
count weights, plus the original native helper's telescopic seven-business-day
prefix and cutoff tail. These two fixing grids have different purposes:
the full grid explains contractual observations, while the native compressed
grid supplies the exact fixing date used in the calibration report.

## Coverage boundary

- Supports terminal Average OIS composite segments, optionally after a
  conventional log-linear discount strip, with strictly increasing pillars.
- Supports self-discounting or an explicitly selected same-currency external
  discount curve; no silent substitution of the projection curve.
- Uses native configured index, calendars, fixed and overnight periods,
  payment conventions, spot lag, and cutoff. Native Prime is a zero-spot-lag
  USD Federal Reserve index.
- Requires strictly future fixing observations (no market fixing snapshot is
  part of this helper-curve API), explicit source rate/spread pairs, and
  positive discount factors.
- Rejects unsupported external projection solve-for-discount, dated helpers,
  nondefault overlap policy, and other interpolation/extrapolation methods.
- This is calibration support, not a general trade-product or automatic
  differentiation claim. Native OIS par sensitivity instruments are a
  separate construction using the source overnight index and MakeOIS defaults.

## Independent native source gate

Run scripts/validate_average_ois_sources.py with the actual native ORE binary,
its Examples directory, and a new output workspace. It stages source inputs
only, runs native ORE afresh, and independently builds INGOT curves using
the staged raw quotes. It verifies unique pillar/report row keys, exact
payment/accrual/fixing dates, currencies, flow types, quote identities and
finite numerical values. The receipt records hashes of the native binary and
all staged input files.

Pinned native ORE source bf423b2, QuantLib-Python 1.44. The fresh base Prime
example yields 23 USD-FedFunds and five USD-Prime pillars. All 1,770 Average OIS
cashflow rows have exact keys and dates; max pillar discount-factor discrepancy
4.81e-9 (native eight-decimal report), maximum cashflow amount difference
6.43e-8 on a one-million notional, discount factors within 5.1e-11.
Academy FC003 separately reproduces all 23 FedFunds pillars and 960 Average
OIS cashflows, max pillar DF difference 4.97e-9 and amount difference 2.68e-8.

Two independent +1 bp raw quote experiments are run in fresh directories:
- the 7Y swap-rate component moves both FedFunds and Prime;
- the 7Y Prime basis-spread component moves Prime and leaves FedFunds unchanged.

The native cashflows and pillar coordinates are independently compared again
after each bump. In the base and both bumped runs report values meet the same
precision gates. The largest absolute DF movement is about 0.0006724 / 0.0005385
in FedFunds / Prime for the fixed-rate bump, and 0 / 0.0005468 for the
Prime-only basis bump.
