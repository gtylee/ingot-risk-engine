# European fixed-coupon convertible bond pricing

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
nonnegative coupon, whole physical share conversion at the final adjusted
payment date, in the bond currency. Settlement and coupon calendars must
agree, payment lag is zero and the payment/schedule conventions match.
The QL contractual coupon dates and amounts (on normalised face) are
checked against the shared INGOT schedule. The QL exercise date is the
actual adjusted maturity, not an unadjusted weekend date.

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
It discounts on a uniform grid, mapping intermediate coupon dates to their
nearest lattice times. Explicit step count and convergence matter. This is a
model-specific bounded contract; early calls/puts, partial or deferred
conversion, premiums, floating coupons, zero volatility, arbitrary term
structures, dynamic issuer credit and broader ORE convertible features
cannot be priced through this API.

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

The general deterministic `ingot.run(AnalyticsRequest(...))` native
portfolio route now also accepts the convertible contract.
`NativeConvertibleSettings` selects the issuer spread and exact volatility
quote ID plus CRR steps; the underlying's spot, dividend and shared
risk-free curve roles come from the common equity selection.
`pricing.convertible_bonds` retains the original typed
`ConvertibleBondPrice` with no fictitious realised cashflows.
See `examples/native_optional_bonds.py` for a mixed portfolio sharing the
equity market with a European option. ORE XML routing, ORE's configurable
convertible engine, sensitivities, realised conversion lifecycle and XVA
remain separate work.
