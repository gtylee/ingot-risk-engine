# Bounded callable fixed-rate bond pricing

`ingot.products.callable_bond` prices a resolved fixed-rate **cash bond** with
full-face issuer call and/or holder put rights. This is a model-specific
standalone product kernel using QuantLib 1.44's one-factor Hull–White or
two-factor G2 Gaussian short-rate lattice. **It is not the native ORE LGM
callable-bond engine.** Model parameters and dated reference/income market
curves are supplied explicitly,
not calibrated. No XML or portfolio dispatcher is added by this kernel.

## Contracts

- `CallableBondContract(bond: BondContract, exercises: tuple[BondExercise, ...])`
  retains the ordinary bond's issue, settlement, coupon, face, security, curve
  and holding contracts. Coupon dates come from `compile_schedule`; the
  QuantLib instrument's contractual payment dates and amounts are independently
  checked against `price_bond` before its callable model is evaluated.
- `BondExercise` identifies one issuer `Call` (holder's value is capped at
  exercise) or holder `Put` (holder's value is floored at exercise). It accepts
  only unconditional discrete Bermudan events, each with a distinct date
  preceding maturity, for the entire outstanding principal. Notice and
  redemption settlement must coincide with the exercise date. A historical
  or today event may be excluded only when `past_exercises_not_taken=True`
  explicitly confirms that the bond remains outstanding after those events.
- `BondExercise.price_per100` is a clean or dirty **price per 100 of face**.
  Native ORE `CallableBondData` represents this as a proportion of par;
  conversion from source ratio to per-100 is the responsibility of any future
  adapter. The input `fee_per100` is an additional signed amount per 100 paid
  to the holder on exercise; a positive amount increases the redemption and a
  negative penalty decreases it. It is not a standalone fee leg.
- `HullWhiteCallableModel(mean_reversion, volatility, time_steps)` identifies
  the rate model and lattice resolution. Parameters must be positive and the
  number of time steps an explicit positive integer. The lattice incorporates
  mandatory payment/exercise dates; grid convergence is a numerical validation
  responsibility.
- `G2CallableModel(mean_reversion_a, volatility_a, mean_reversion_b,
  volatility_b, correlation, time_steps)` specifies the two positive factor
  speeds, positive volatilities, correlation in [-1,1] and positive step count.
  The native `ql.G2` model uses the same contractual tree and supplied
  discount curve; model calibration is not implied.

## Exercise, accrual and settlement semantics

The exercise redemption quote is converted explicitly to an equivalent dirty
price:

    dirty = source_quote + (accrued if Clean else 0)
                         - (accrued if not include_accrual else 0)
                         + fee_per100
    monetary_redemption = face * dirty / 100

The clean/dirty and include-accrual transformations correspond to the native
ORE `getCallPriceAmount` logic in `numericlgmcallablebondengine.cpp`, but the
accrued amount here follows **QuantLib's dated fixed-coupon convention**, not
ORE's LGM model-time accrual interpolation. `ResolvedBondExercise` records
both figures, the effective dirty quote and monetary redemption. A coupon due
on the exercise date is paid separately; its accrued amount is excluded from
the strike rather than paid twice. Negative effective redemption is rejected.

The Hull–White or G2 tree is fitted to the resolved bond reference discount curve,
including any caller-specified continuous security zero-rate spread. A
separate income curve compounds ex-settlement NPV to settlement, consistently
with the ordinary-bond market contract. QuantLib's callable lattice removes
cashflows through the settlement date; when there are such live contractual
payments, INGOT adds their ordinary NPV back to monetary NPV but not to
settlement value. Live exercises on or before settlement are rejected.

`CallableBondPrice` retains holding-independent clean, dirty and accrued
quotations, plus signed monetary NPV, settlement value and accrued interest.
`signed_stripped_bond_npv` is the value of the underlying ordinary bond and
`signed_embedded_option_npv = signed_npv - signed_stripped_bond_npv`. For a long
position an isolated issuer call has nonpositive option value; an isolated
holder put has nonnegative option value. Short and zero holdings affect only
monetary values, never the exercise decision or quotation. With no live rights,
valuation reduces exactly to the ordinary-bond kernel, recorded separately as
`ordinary_bond_no_live_exercise`.

## Verification

Independent QuantLib fixed and callable instruments validate the same model,
market and economic terms, including a non-par redemption of 103.25, large
non-100 face, a stub first coupon, negative rates, combined call/put rights,
and a holder short position. A near-certain issuer exercise with a separate
due coupon and fee is independently reproduced by discounting every coupon
through the exercise date plus face-scaled redemption. A GBP case with
renamed market curve IDs verifies that currency and curve identities are
configured. Other checks cover the separate income curve, payments before
settlement, accrued price transformation and exact no-call reduction. For a
single issuer call, the price per 100 converges as follows (same inputs):

| Lattice time steps | Dirty quote per 100 |
| ---: | ---: |
| 200 | 101.9861470113 |
| 400 | 101.9866149627 |
| 800 | 101.9869964869 |

The 400-to-800 difference is 0.0003815242 per 100 (non-monotone convergence is
expected near a discrete exercise boundary). An independent QL G2 instrument built from the identical raw dated
log-linear discount knots also matches monetary NPV/settlement at 1e-7 and
clean/dirty quotation at 1e-10 (large face, non-par redemption, short-rate
correlation). These tests do not claim that a
specific callable LGM original ORE XML example has reached parity. The native
ORE C++ callable builder, QuantExt `NumericLgmCallableBondEngineBase` and
PythonOreRunner's documented callable-bond LGM implementation are convention
and architecture references, not runtime dependencies. No FastRisk code or
native ORE output is used for pricing.

## Native portfolio entrypoint

The general `ingot.run(AnalyticsRequest(...))` deterministic native portfolio
accepts callable bond contracts alongside swaps, cash bonds, convertibles and
equity options. `NativeCallableBondModelSelection` binds the explicit model
to a security ID, and `NativeProductMarketInputs` selects security spreads
against the common curve inventory. The result's `pricing.callable_bonds`
contains the original typed `CallableBondPrice` result. See
`examples/native_optional_bonds.py`. This is native pricing orchestration,
not ORE XML/model calibration, XVA or sensitivity support.

## Scope guards

The underlying must be a constant-face coupon-bearing fixed-rate bond with a
single calendar and zero payment lag for active exercise. The wrapper rejects
explicit amortisation, segmented/stepped coupons and ex-coupon terms rather
than reusing a constant-face tree incorrectly. The tree does not
support credit-risky callable dynamics/recovery, floating or zero-coupon
callable bonds, partial exercise, contingent triggers, advance notice,
deferred settlement, a separate cash-settled option, American rights, or
same-date competing call and put rights. QuantLib 1.44 would silently snap an
exercise in the 1/52-year window just before a coupon payment to the coupon
payment date. The kernel explicitly rejects that event timing rather than
misreport the contractual exercise date. Prior exercise must be explicitly
acknowledged as unused. The existing ordinary fixed bond limits on dated
curves/day-count/schedules apply. All scope guards fail closed; no unsupported
legal term is silently ignored.

Further work: make callable credit model parameters and reference-market
calibration explicit, implement exact notice/exercise/settlement lifecycle
and compare a native ORE LGM run with independently shared raw source inputs.
