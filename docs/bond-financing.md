# Deterministic bond forwards and repos

The products reuse the ordinary cash bond engine, including its coupon
schedule, projection and fixing roles, principal repayments, quantity and
security spread. They implement bounded ORE-style deterministic economics
and are available in the native Python `Portfolio` / `run` dispatcher.

## Bond forward: two settlement clocks

Reference: ORE C++ `ForwardBond::build`,
`DiscountingForwardBondEngine::calculate` and
`DiscountingRiskyBondEngine::forwardPrice`.

For an issued non-credit bond, let `T` be forward maturity and `S` the
bond's calendar-adjusted rolling spot settlement from `T`. The reference
curve values bond cashflows, the selected income curve supplies financing
carry, and the forward contract discount curve values the resulting payoff.
With today's curve reference date equal to the market valuation date:

    carry PV = sum of reference-discounted live bond flows paid by T
    dirty forward amount = (live bond PV - carry PV) / incomeDF(T)
    clean forward amount = dirty forward amount - accrued(S)

The implementation sums the entitled flows directly, avoiding subtraction
of a large carry PV from an almost equal bond PV. A coupon or repayment
on the forward maturity belongs to carry, not the forward buyer.
Importantly, native ORE selects remaining flows using `T`, **not** `S`.
A payment strictly between those dates remains in the source forward
amount; accrued interest uses `S`. This is an explicit source pricing
convention rather than a claim about every secondary-market delivery rule.

The strike unit is either an absolute currency amount (ORE `Amount`) or
a per-100 quote times the outstanding face at `S` and positive quantity.
A clean strike adds monetary accrued interest at `S`; a dirty strike
already includes it. Physical payoff is discounted to `S`, cash payoff
to the separately supplied date. The long pays the agreed dirty strike
and receives forward bond economics; the short reverses that sign.
Optional positive compensation is paid by the long on its explicit date,
no later than maturity, and settled compensation is excluded. This is
reported separately rather than being folded into the forward payoff row.

A continuous security spread applies to the reference curve and, only
when explicitly selected, to the income curve. The forward payoff
discount role remains distinct. No virtual spot-market date is used to
manufacture future historical fixings.

## Established repo: funded position and return of principal

Reference: ORE C++ `BondRepo::build`, the
`DiscountingBondRepoEngineBuilder` and `DiscountingBondRepoEngine::calculate`.

A repo here is an **already funded** position, with positive security
quantity and explicit cash financing principal (the caller determines the
initial cash proceeds, including any agreed haircut). The cash leg is a
fixed, term-IBOR or standard compounded-overnight schedule. Its signed
future interest payments and exactly one final principal repayment are
discounted using the bond's explicit income curve, without automatically
applying the security's own spread to funding. Floating funding requires
its named index projection, even if its role and another yield curve
resolve to the same physical curve. The cash payer receives the security
asset and owes the cash leg; the reverse position has the opposite signs.

    cash leg NPV = signed PV of remaining interest and final cash principal
    security leg NPV = opposite-signed underlying bond NPV
    repo NPV = cash leg NPV + (security leg NPV if include_security_leg else 0)

Use `include_security_leg=False` to request a cash-only financed position
when that leg is the intended accounting scope. The receipt still
identifies the security leg value. This is not a second independent
valuation of any initial cash transfer and not a manufactured future
security return cashflow. No automatic haircut calculation, re-margining
or accounting accrual engine is implied.

## Native request

The following is the composition of typed products into an existing
in-memory market. Assume `bond` is an existing issued ordinary
`BondContract` with explicit reference and income IDs, positive quantity
and the market's reporting currency. Assume `repo_terms` is an existing
`ScheduleTerms` with no principal exchange flags and a cash financing
schedule already drawn at the request's as-of date. All role IDs must
resolve from the same `MarketInputs` / `MarketConfiguration`, including
`forward-discount` and every bond/funding projection index.

```python
from datetime import date

from ingot import (
    AnalyticsRequest,
    AnalyticsSelection,
    BondForwardContract,
    BondRepoContract,
    Portfolio,
    run,
)

forward = BondForwardContract(
    trade_id="forward-1",
    bond=bond,
    forward_maturity=date(2027, 6, 14),
    settlement_type="Cash",
    strike=101.25,
    strike_unit="per100",
    price_basis="clean",
    long_in_forward=True,
    discount_curve_id="forward-discount",
    cash_settlement_date=date(2027, 6, 16),
    compensation_amount=0.0,
    compensation_date=None,
)

repo = BondRepoContract(
    trade_id="repo-1",
    bond=bond,
    cash_leg=repo_terms,
    include_security_leg=True,
)

result = run(request=AnalyticsRequest(
    context=context,
    portfolio=Portfolio(trades=(forward, repo)),
    market=market,
    market_configuration=configuration,
    settings=settings,
    product_market=product_market,
    analytics=AnalyticsSelection(
        pricing=True,
        cashflows=True,
        calibration=False,
        simulation=False,
        exposure=False,
        xva=False,
        sensitivity=False,
    ),
    model=None,
    scenario=None,
    credit=None,
    risk=None,
))

print(result.pricing.npvs)
print(result.pricing.bond_forwards[0].accrued_amount_at_delivery)
print(result.pricing.bond_repos[0].cash_leg_npv)
```

The native request reports typed product detail, not rows masquerading as
swap cashflows. Setting `cashflows=False` retains monetary results and
source identities while removing detailed payout, carry, entitlement
and nested financing/security payment rows.

## What is supported

- Fixed, term-IBOR, zero-coupon and amortising non-credit forward bonds.
  Contractual dated cashflows and current outstanding face survive
  principal schedule changes. Clean and dirty, cash and physical
  settlement, total or per-100 strike and both payoff directions.
- Established repo cash legs with fixed (including negative) rates,
  term-IBOR or standard compounded overnight, explicit independent
  financing principal, positive bond quantity and optional security leg.
- Explicit same-reporting-currency market role binding. Curve recipes can
  be resolved like other native products; no source XML or native ORE
  output is used as input.

This is not callable/convertible/credit-contingent bond financing,
ex-coupon delivery, futures conversion-factor or treasury-lock valuation,
overnight forward-delivery accrued interest, post-maturity forward
settlement, a forward-starting unfunded repo or an accrued-only repo
engine. The native dispatcher rejects same-day-flow inclusion, unsupported
credit-grid controls and advanced non-swap analytics. There is no stochastic
repo/XVA, AAD or sensitivity coverage through this deterministic dispatcher.
For separately scoped LGM fixed/zero-security forwards and established repos
with static credit, see [mixed financing XVA](native-mixed-bond-exposure.md).

## Verification

The product tests construct independent actual QuantLib 1.44 schedules,
cashflows, settlement-accrual and discount curves; native API tests value
a mixed cash bond, floating bond forward and floating repo with separate
6M and 3M projection curves, an independent payoff curve and actual
historical fixings. The native source files define the tested formulas.
There is no claim of a fresh native ORE executable run or output-file
parity for either new product.
