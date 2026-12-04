# Overnight coupon arithmetic

`ingot.cashflows.overnight` values one caller-resolved coupon. Each
`OvernightPeriod` provides an accrual start, exclusive end, and fixing date.
The fixing applies across all calendar days in that span, including weekends
and holidays. The caller supplies the period dates, payment date, index name,
and an explicit Actual/360 or Actual/365 day count basis. No currency basis
is inferred; EUR ESTR and USD SOFR commonly use 360, while GBP SONIA uses 365.

Historical and projected rates are separate date-keyed mappings. Fixings before
the valuation date must be historical; the required `today_fixing` argument
states whether a fixing dated today has been published. Missing rates fail.
Accrued amount counts completed calendar days through the valuation date.

For rates `rᵢ` and accrual fractions `dᵢ`, compounded interest is
`gearing × (∏(1 + rᵢdᵢ) − 1) + spread × ∑dᵢ`. Averaged interest is
`gearing × ∑rᵢdᵢ + spread × ∑dᵢ`. Amount is interest times nonnegative
notional and `payer_sign` (+1 or −1). The reported coupon rate divides
interest by the total accrual fraction. The payment date is already resolved;
this module does not apply a calendar or lag.

This bounded implementation supports unshifted observations and spread outside
the compounding product. It rejects lookback, observation shift, lockout,
rate cutoff, and nonpositive compound factors. It does not build a market leg,
handle caps/floors, or claim full ORE coupon parity.

Source convention: pinned native Engine `bf423b2bf`,
`OREData/ored/portfolio/legbuilders.cpp` and `legdata.cpp` (`makeOISLeg`).
