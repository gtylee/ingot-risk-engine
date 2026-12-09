# Fixed-coupon convertible bond pricing

A bounded deterministic pricing lane uses QuantLib's
`ConvertibleFixedCouponBond` and `BinomialCRRConvertibleEngine` (the
Tsiveriotis-Fernandes credit-spread lattice), not a transplant of FastRisk
or a claim of native ORE convertible model parity.

## Terms and money

The contract wraps INGOT's existing `BondContract` and coupon schedule.
`conversion_ratio` means actual shares per one contractual bond of its
declared face amount. The QuantLib convertible constructor fixes its face to
100, so the model receives

```
shares_per_100 = conversion_ratio * 100 / face_amount
redemption_conversion_price = redemption_per100 / shares_per_100
currency_npv = ql_npv_per_100 * (face_amount / 100) * holdings
```

Redemption percentage and face are separate quantities. Holdings are signed;
they scale monetary NPV, settlement value and accrued amount, not per-100
clean or dirty price. The price includes optional conversion, and does not
publish promised coupon/redemption payments as realised conversion cashflows.

Supported terms are a single constant-face receiver fixed-coupon leg, with
nonnegative coupon and whole, immediate physical share conversion in the bond
currency. The final conversion date is the adjusted final payment date. Settlement and coupon calendars must
agree, payment lag is zero and the payment/schedule conventions match.
The QL contractual coupon dates and amounts (on normalised face) are
checked against the shared INGOT schedule. The final QL exercise date is the
actual adjusted maturity, not an unadjusted weekend date.

### Early conversion and immediate call/put rights

`ConvertibleBondContract.exercise_date` remains the terminal adjusted maturity;
`exercise_style` and `conversion_dates` specify the holder's conversion right:

| Style | Conversion dates |
| --- | --- |
| European (default) | Terminal adjusted maturity alone; no separate date list needed. |
| American | Exactly two ordered dates: inclusive start and terminal maturity. |
| Bermudan | At least two strictly ordered dates, ending at terminal maturity. |

All dates are explicit resolved contractual dates. Earlier share delivery is on
the respective exercise date, not on the terminal delivery date. The contract's
`conversion_settlement_date` records that terminal delivery date. Deferred or
partial conversion and cash instead of shares remain unsupported.

`callability` contains dated `BondExercise` issuer calls or holder puts, with
an optional `ConvertibleSoftCall` wrapper around an issuer call. These are
discrete, full-face, immediate rights. Exercise prices are per 100 of face.
For example:

```python
from datetime import date
from ingot.products.callable_bond_terms import BondExercise
from ingot.products.convertible_terms import ConvertibleBondContract, ConvertibleSoftCall

contract = ConvertibleBondContract(
    bond=bond,  # existing constant-face fixed-coupon BondContract
    underlying_id="QuotedEquity",
    conversion_ratio=50.0,  # shares per contractual bond, not per 100
    exercise_date=adjusted_maturity,
    exercise_style="American",
    conversion_dates=(date(2025, 7, 9), adjusted_maturity),
    callability=(
        BondExercise(exercise_date=date(2026, 4, 9), exercise_type="Put", price_per100=100.0),
        ConvertibleSoftCall(
            exercise=BondExercise(exercise_date=date(2026, 10, 9), exercise_type="Call",
                                  price_per100=106.0),
            trigger_ratio=1.10,
        ),
    ),
)
```

The coupon schedule determines accrual. Clean redemption quotes add accrued;
`include_accrual=False` subtracts it, even from a dirty quote. `fee_per100`
explicitly adjusts the holder's cash redemption. The resolved dirty price is
passed to QL, using the same amount helper as the ordinary callable bond.
The result records accrued per 100, effective dirty cash-redemption price,
amount on full contractual face and whether a scheduled coupon is due.
Actual holdings scale the overall monetary value once, not this per-instrument
exercise receipt.

Soft call is a single-date stock trigger: QuantLib enables the issuer's call
when the stock at the exercise node reaches `trigger_ratio × redemption_per100
/ conversion_ratio_per100`. It gives the holder an immediate conversion
alternative, even if no voluntary conversion was scheduled that day. No
N-of-M lookback, make-whole ratio increase, advance call notice or deferred
redemption settlement is implemented. Continuous American **call/put** windows
are likewise not represented by the discrete QL callability schedule.

Mark outstanding holdings after as-of dated events. Earlier or same-day
discrete exercise dates are removed only when the caller explicitly asserts
`past_exercises_not_taken=True`. An ongoing American window remains exercisable
as of the mark; its elapsed start requires the same acknowledgement and is
clipped to as-of to avoid a negative stopping time. This is not a reconstruction
of a converted or called bond's subsequent lifecycle.

An early-option CRR tree uses uniform time steps. Distinct actual exercise,
window-boundary and coupon dates must not snap to the same lattice node, nor
may a future option snap to as-of or the terminal redemption node. A coarse
conflicting grid is rejected and must be refined. Multiple call/put rights on
the same actual date are also rejected. A call/put and coupon or conversion
on the **same** actual date are allowed with QL's explicit event order:
call/put, then scheduled coupon, then voluntary conversion. For hard calls,
QL permits conversion as the call alternative when the voluntary conversion
right is live; outside that right it caps continuation at the cash call amount.

## Market and model boundary

QuantLib's CRR engine samples risk-free and dividend yields at maturity,
then constructs a **constant-coefficient** stock process and a blended
risk-free/credit-spread discount lattice. The lane requires an explicit
flat risk-free curve and flat dividend curve, plus a positive selected
constant Black volatility and a nonnegative flat issuer spread for the
security. It rejects nonflat curves rather than silently flattening them.

Both the bond discount/reference curve and equity risk-free role must bind the
**same** identified curve and contents: the TF CRR engine provides no
independent discount curve. An independent discount handle would be ignored.
The dividend curve has its own role and identity. The three rates/dividend/
volatility clocks must agree, since the tree's time coordinate is the
risk-free day count. The maturity Black volatility point retains its
source strike; it is explicitly treated as a constant model coefficient.
No smile, discrete dividends, quanto, separate funding curves, default
probability curve or recovery model is inferred.

The QL lattice begins at bond settlement and returns the settlement value
as NPV. To report a genuine market-asof monetary value, this first lane
requires zero settlement days and actual settlement equal to asof (including
the calendar and issue date). Future issuance and expired or expiry-day bonds
are unsupported. Reference-date payments are treated as settled. QL's global
evaluation and cashflow-inclusion settings are restored after valuation.

Within the model, conversion replaces redemption **and the final coupon**:
the lattice adds that coupon before comparing to the share conversion value.
It discounts on a uniform grid, mapping coupon and permissible exercise dates
to their nearest lattice times; distinct early events must not collapse onto
one node. At an early conversion node QL similarly compares the stock value
after the call/put and any same-node coupon. Conversion itself supplies no
additional accrued-interest cash premium. Explicit step count and convergence
matter. Partial/deferred conversion, conversion premiums, contingent or
mandatory conversion, changing conversion ratios, floating coupons, zero
volatility, arbitrary term structures, dynamic issuer credit and broader ORE
convertible features cannot be priced through this API.

### What is (and is not) shared with native ORE

The pinned ORE source `bf423b2bfe863914618ff8062a28c58038a0d0ab` in
`OREData/ored/portfolio/convertiblebond.cpp` resolves discrete and continuous
call/put and conversion schedules from trade data, including clean/dirty and
`IncludeAccrual`, conditional soft triggers and make-whole details. Its
`QuantExt/qle/pricingengines/fddefaultableequityjumpdiffusionconvertiblebondengine.cpp`
uses a defaultable-equity finite-difference model, not this CRR spread tree.
ORE's forced conversion can add accrual, uses a nominal/current-ratio soft-call
barrier and a strict comparison, and handles wider path-dependent events.
QL's `ql/pricingengines/bond/discretizedconvertible.cpp` instead uses the
ordered node operations and redemption-based one-spot trigger described above.
These are materially different conventions/models; matching the QL instrument
is not a native ORE convertible parity claim, and unrepresented ORE terms must
not be silently translated into a simpler QL contract.

Each result records its market identity, separate source role identities,
selected quote identities and values, effective model coefficients, clock,
lattice step count and both contractual and normalised conversion ratios.

## Usage and evidence

Construct a `ConvertibleBondContract` from
`ingot.products.convertible_terms` and a `ConvertibleBondMarket` from
`ingot.market.convertible_bond`. Call
`ingot.products.convertible_bond.price_convertible_bond(contract, market,
time_steps=...)`.

Run the synthetic example:

```sh
PYTHONPATH=src python examples/native_convertible_bond.py
```

The tests compare with an independently assembled QuantLib CRR instrument
using original schedule terms, verify non-100 face and signed holdings,
check accrued and settlement value, verify quote/curve provenance and
independent market bumps, and check high-step convergence to a straight
spread-discounted bond when conversion is deeply out of the money and to
the European terminal-conversion limit with zero issuer spread. These
comparisons establish the specified QL model and units, not native ORE
convertible parity.

The early-option tests independently construct native QuantLib exercise,
callability and schedule objects. GBP, USD (ACT/360 model clock) and CHF
cases include non-par redemption, non-100 face, signed holdings, a coupon-date
call, an off-coupon put with explicit accrual/fee treatment and a soft call.
NPV, settlement, clean/dirty and accrued values reconcile. Market bumps to
spot, dividend, spread and volatility reprice against separate QL instruments.
A deep-out-of-money conversion limit separately discounts the actual remaining
coupons and certain call/put redemption, including off-coupon accrued interest,
within one basis point of par on a fine grid.

An illustrative 1,024-step zero-spread GBP example, 6% dividend yield, yields:

| Contract | Dirty price per 100 |
| --- | ---: |
| European conversion | 106.667685 |
| Bermudan conversion | 107.078112 |
| American conversion | 107.528837 |
| American with hard call | 102.720062 |
| American with 1.2× soft call | 107.519398 |
| American with holder put | 120.495059 |

All six prices match the independent QL setup in that test; optionality
monotonicity at zero spread is also checked. These are synthetic examples;
credit-sensitive conversion boundaries require fine-grid convergence rather
than assuming every successive CRR price is monotone.

The general deterministic `ingot.run(AnalyticsRequest(...))` native
portfolio route now also accepts the convertible contract.
`NativeConvertibleSettings` selects the issuer spread and exact volatility
quote ID plus CRR steps; the underlying's spot, dividend and shared
risk-free curve roles come from the common equity selection.
`pricing.convertible_bonds` retains the original typed
`ConvertibleBondPrice`, including early exercise and past-right receipts,
with no fictitious realised cashflows.
See `examples/native_optional_bonds.py` for a mixed portfolio sharing the
equity market with a European option. ORE XML routing, ORE's configurable
convertible engine, sensitivities, realised conversion lifecycle and XVA
remain separate work.
