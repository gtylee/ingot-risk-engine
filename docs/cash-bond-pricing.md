# Cash bond pricing foundation

`ingot.products.bond` provides a source-independent, deterministic cash bond
kernel. It does not read ORE XML, native output or FastRisk source code. Product
scope is guided by ORE `BondData`/`Bond::build`, `BondDiscountingEngineBuilder`
and `QuantExt::DiscountingRiskyBondEngine` (in the local ORE C++ reference),
and PythonOreRunner's `BondTradeSpec`/bond scenario-pricing implementation.
FastRisk's documented vanilla-bond capability served as an inventory input;
no FastRisk implementation was copied.

## Contract and market roles

- `BondContract` resolves identity, currency, issue and maturity, contractual
  face, signed holdings, settlement lag/calendar and redemption **per 100**,
  with no coupons, a single `ScheduleTerms`, or contiguous
  `BondCouponLeg` segments. Each can contain explicit `BondRateStep`
  values on adjusted coupon accrual starts (fixed rate or floating spread).
  A `PrincipalSchedule` specifies fully retiring `PrincipalRepayment`
  entries, keeping face-reduction effective dates distinct from payment
  dates. Ordinary coupon bonds require each reduction to match a coupon
  accrual end and payment; arbitrary intra-period paydowns are rejected.
  With no explicit ledger the face is redeemed once at maturity. Principal
  is not an issuance cashflow or swap principal exchange. Fixed, term IBOR,
  and standard compounded overnight coupons use the same shared evaluator.
  For non-credit fixed/IBOR bonds `BondExCouponTerms` specifies a cash
  coupon ex-date; negative settlement accrued interest is not clipped.
- `price_bond(contract, market, projection_curve_id=..., credit=...)` takes
  `MarketInputs` with named, currency-tagged `DatedCurve` values and explicit
  historical fixings. The contractual reference yield curve discounts
  cashflows. The optional income curve compounds the value to settlement;
  absent an income identifier the reference role is used. A floating bond
  requires an explicit projection ID for every floating index (including
  when the same physical curve serves more than one role). Multi-index
  segments use the `projection_curve_ids={index: curve_id, ...}` argument.
  The native API uses `MarketConfiguration.projection_curves` for all such
  segments. The curve view is the existing dated
  log-linear discount/ACT365F-or-ACT360 format, not a newly inferred curve.
- `BondCreditTerms` binds a named `HazardRateNodes` or
  `SurvivalProbabilityNodes` curve to the contract's credit curve ID and an
  explicit recovery rate. Either both credit role and data are provided or
  neither. A credit-zero curve is still distinguishable from no credit role.
  Security-specific curves/recovery must be resolved externally, consistently
  with the ORE market builder, before calling the kernel.
- Settlement is `max(issue_date, settlement_calendar.advance(asof, days))`,
  matching QuantLib. Coupon bonds redeem at the last coupon's adjusted
  payment date; zero-coupon redemption is calendar-adjusted according to the
  supplied convention. No future-settlement date is treated as a fixing
  observation date: coupons retain their valuation-date information set.

## Monetary value versus quotation

`BondPrice.signed_npv` includes live payments before settlement as well as the
remaining bond value. `signed_settlement_value` excludes contractual payments
which have occurred by settlement, depending on the explicit date-flow flag,
and applies the selected income curve (and survival conditioning for credit).
All signed monetary values include holdings. `dirty_price_per100`,
`clean_price_per100`, and `accrued_per100` do not include holdings and are quoted
per 100 of outstanding face at settlement, not original face or redemption amount.
A reduction is effective for accrual at its effective date, but reduces the
settlement quotation denominator only at its payment date. They remain defined for zero
holdings and become zero once face has retired at settlement. `signed_accrued_amount`
is the monetary **settlement-date** accrued interest. Clean equals dirty minus
accrued. For overnight accrued interest the resolved full coupon rate is
applied to elapsed accrual, as in ORE's QuantExt `FloatingRateCoupon` convention;
QuantLib's partial compounded overnight accrued differs.

## Credit convention

The standard conditional-on-survival ORE discounting engine convention is used,
with credit and yield curves anchored to as-of. Each contractual payment is
weighted by survival to its payment date and discounted by the reference yield
curve including any supplied continuous security zero-rate spread.

For a live coupon with accrual interval `[a, b]`, where `a = max(asof,
accrualStart)`:

    expected recovery = nominal * recovery * (S(a) - S(b))
    recovery PV = expected recovery * referenceDF(a + floor((b-a)/2))

The midpoint is a *calendar date*, not half a model-time day. A redemption-only
bond uses configurable recovery-period steps (ORE default `3M`); the native
redemption-only engine uses the actual redemption amount as the recovery
nominal. For ordinary par redemption this equals face. Recovery contributions
are included in the engine's settlement PV bucket, even when the integration
interval begins before settlement. Settlement compounding is
`1 / (incomeDF(settlement) * S(settlement))`; a security spread is included on
the income curve only when the caller selects that policy.

Returned cashflow records distinguish contractual payment probability from
expected recovery amounts and identify payments before settlement, coupon rate,
fixing source and coupon/recovery intervals. Discount, income, projection and
credit source identities are recorded. Past paid coupons are not evaluated and
do not require historical fixings.

## Validation

Tests in `tests/unit/products/test_bond.py` compare independent QuantLib 1.44
fixed-rate and zero-coupon bonds, short/zero holdings, non-par redemption,
first stubs, negative yields, settlement and maturity boundaries, term FRN with
an observed fixing and separate projection, GBP SONIA floating bond, and
credit/recovery results. Credit tests include zero-hazard identity, closed-form
constant-hazard/interest recovery, and a separate QuantLib-built coupon schedule
plus ORE native midpoint recovery/settlement algebra. No native ORE run is
claimed; existing native source, rather than recorded native outputs, defines
the recovery convention.

An offline cross-check of the same independent QuantLib-built coupon cashflows
against PythonOreRunner's compiled single-scenario NumPy bond kernel returned:

| Hazard | INGOT NPV | PythonORE NPV | Difference |
| --- | ---: | ---: | ---: |
| 0% | 1,257,539.192032291 | 1,257,539.192032291 | 0 |
| 4% | 1,179,613.124330349 | 1,179,612.059173683 | 1.065156665 |

The latter discrepancy is the legacy PythonORE interpolation at fractional-day
midpoints versus C++ ORE's integral date midpoint (discount only; contractual
flows and survival intervals unchanged). INGOT follows the C++ date convention.
The independent calendar-date recovery test reconciles to `1e-8` in monetary
PV. These are synthetic same-input checks, not original ORE example acceptance.

Additional independent QuantLib checks in `test_principal_bond.py` cover
amortised and stepped fixed bonds, mixed fixed/IBOR segments, multiple term
index projection roles, ex-coupon entitlement and negative accrued interest;
credit recovery uses the loan's outstanding face on the coupon interval.

## Native portfolio entrypoint

The general native `ingot.run(AnalyticsRequest(...))` deterministic route
now accepts these bond contracts, along with swaps and equity options.
See [Native Python pricing and analytics](native-python-api.md) and
`examples/native_mixed_portfolio.py`. The common yield curve inventory is
resolved once, and `NativeProductMarketInputs` selects the contract's credit
and security settings. Typed bond values and cashflows are returned
under `result.pricing.bonds`.

## Explicit remaining boundaries

No ORE XML routing, security reference-data merging, bond forward, callable
or convertible pricing in this cash-bond kernel, gearing/caps/floors or
in-arrears FRNs, arbitrary intra-period paydowns, zero-coupon amortisation,
overnight or credit-risky ex-coupon periods, special Actual/Actual ICMA
reference periods, indexed-redemption pricing in this ordinary cash-bond
kernel, credit-spread-as-hazard mode, or stochastic bond exposures are claimed
here. See [CPI bonds and mortgage pools](deterministic-inflation-mortgage-bonds.md)
for separate deterministic product contracts. A new source adapter must reject unsupported legal terms
rather than silently omit them. The ORE discounting builder has additional
security-spread/credit-curve behaviours beyond this initial bounded kernel.

For deterministic forward delivery and financing of the same cash bond, see
[bond forwards and repo](bond-financing.md).

For the separate, explicitly attributed native LGM cash-holding and derivative
scenario lane, see [mixed bond exposure and XVA](native-mixed-bond-exposure.md).
It does not add cash holdings to ordinary derivative counterparty exposure.
