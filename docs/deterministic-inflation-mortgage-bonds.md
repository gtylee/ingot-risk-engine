# Native deterministic CPI bonds and mortgage pools

These are explicit, file-free contracts on the existing native market
inventory, not claims of native ORE XML, model calibration, XVA, or market
risk support. `ingot.run` validates the selected roles before building the
common yield curves, and uses the same product kernels available for
individual valuation.

## CPI-linked bullet cash bond

Provide a `BondContract` with one fixed-rate coupon schedule (or no coupons)
and no amortisation, credit, ex-coupon or optionality. Wrap it in
`InflationBondContract` with the contractual base CPI level, not the curve's
rolling base CPI. Coupon and redemption indexation are independent choices.

```python
linked = InflationBondContract(
    bond=bond,
    index_name=index_name,
    inflation_curve_id=inflation_curve.curve_id,
    base_cpi=contractual_base_cpi,
    observation_lag="2M",
    interpolation="Flat",
    coupon_indexed=True,
    redemption_indexed=True,
    deflation_floor=False,
)
product_market = NativeProductMarketInputs(inflation_curves=(inflation_curve,))
```

Here `bond.reference_curve_id` selects the nominal discount curve,
`bond.income_curve_id` selects the optional settlement income curve and the
contract's inflation curve ID binds an exact supplied `InflationCurve`.
The curve must be zero inflation (ZC), its index, currency and as-of must
match, and it owns its historical monthly CPI observations and explicit
seasonality. No missing historical observation is inferred from a nominal
curve or ambient fixing state. QuantLib's native CPI coupon and cashflow
objects determine the projected index ratio.

The result's `pricing.inflation_bonds` contains actual nominal currency
NPV, settlement and accrued amounts, nominal per-100 quotations, the
contractual base CPI, inflation curve identity and CPI fixing source per
payment. These are **nominal**, not market real-price quotes. Principal
observation and payment dates remain distinct when a coupon remittance
has a lag. A deflation floor can be evaluated if the relevant CPI ratio is
already fully observed; a future floor needs an option valuation model and
fails closed. Independent QL CPIBond tests cover UK RPI flat and EU HICPxT
linear observation geometry.

## Mortgage pass-through pool

A pool's observed face, balance date and remaining term are contractual
input. Provide the weighted-average borrower coupon (WAC) separately from
the annual investor pass-through coupon. Supply exactly one deterministic
prepayment assumption.

```python
pool = MbsPoolContract(
    trade_id="pool-position",
    security_id="pool-security",
    currency=currency,
    balance_date=market.asof,
    outstanding_face=1_000_000.0,
    holdings=1.0,
    age_months=60,
    remaining_periods=240,
    period_months=1,
    annual_wac=0.048,
    annual_pass_through_rate=0.041,
    payment_calendar=calendar_name,
    payment_convention="Following",
    payment_delay_days=15,
    end_of_month=True,
    discount_curve_id=discount_curve_id,
    prepayment=MbsConstantCPR(annual_cpr=0.12),
    contractual_payment=None,
    allow_final_balloon=False,
)
product_market = NativeProductMarketInputs(mbs_security=(
    NativeMbsSecuritySettings(
        security_id=pool.security_id,
        discount_spread=0.002,
    ),
))
```

For constant annual CPR, prepayment probability over `m` months is
`1 - (1 - CPR)^(m/12)`. Each period first pays scheduled borrower principal,
then applies that probability to remaining face. `MbsPSA` ramps monthly
CPR up to its configured multiple of 6% at month 30. A
`MbsRefinancingCPR` rule uses a separate, caller-supplied annual mortgage
rate and explicit bounded incentive parameters. Shifting the discount curve
alone does not silently shift the refinancing rate.

Without a contractual total payment, the surviving pool recalculates level
amortisation for the remaining term. An explicit aggregate borrower payment
is also possible; negative amortisation is rejected, and any maturity
balloon must be explicitly allowed. Projected principal uses the same
`PrincipalSchedule` conservation ledger as amortising cash bonds. The
settlement assumption is a completed accrual boundary equal to as-of, not
secondary-market settlement of partial-period remittance.

`pricing.mbs_pools` contains signed monetary PV, principal and interest,
per-100 observed face value, weighted-average payment life (ACT/365F),
projected payment and principal details, the exact prepayment assumption,
and the chosen discount-curve
identity/spread. The supplied spread is discounting only, not a stochastic
OAS. No defaults, servicing advances, stochastic borrower response or
unsupported term structure prepayment model is inferred. Independent
annuity/CPR calculations and native QL cashflow discounting verify the
deterministic payment mechanics.

All raw market inputs and assumptions are explicit; there are no runtime
reference outputs or Fast Risk pricing implementations. Both products
currently support deterministic local/reporting-currency valuation only.
