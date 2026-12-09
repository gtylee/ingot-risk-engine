# Source OIS discount and projection roles

A standard OIS calibration instrument has two economically different curves:

- The overnight **projection** curve determines compounded coupon amounts.
- The **discount** curve weights these cashflows at their payment dates.

When the selected source curve is the projection being bootstrapped, an explicit different DiscountCurve must be supplied as the actual discount handle to the rate helper. Before the fix, three configurable raw helper routes silently self-discounted OIS and could report a perfectly small quote residual even when the discount dependency was wrong. They now use the same source-resolved OIS factory for curve construction, calibration evidence and live helper cashflows.

The resolved standard OIS source convention follows pinned ORE YieldCurve::addOISs and QuantExt::OISRateHelper::initializeDates:

- Required index, spot lag, and fixed-day counter.
- Optional payment lag, payment adjustment/calendar, frequency, schedule rule and EOM (native default false).
- Compounded overnight pricing; no silently invented averaging, lookback, observation shifts or arrears adjustments.
- Pinned native ORE parses FixedCalendar, FixedConvention and RateCutoff, but its standard curve helper does not apply them: the accrual schedule uses the index calendar and QuantLib MakeOIS's ModifiedFollowing default, and no cutoff is forwarded. The source terms remain resolved and validated rather than being silently replaced by unsupported coupon behavior.

Self-discounting works when the discount ID is omitted or equals the curve ID. External discount dependencies require an explicitly selected curve with the same reference date. External projection with unknown discount is a valid QuantExt native use case, but the exposed QuantLib-Python OISRateHelper always clones the overnight index onto the curve being solved. That branch therefore **fails closed**; both externally supplied curves also fail since no unknown remains. Dated OIS, specialised CDI OIS, average OIS and unsupported coupon-convention variants are outside this standard helper path. This is a scoped implementation, not a claim of all ORE OIS coverage.

The two fixed-source-only legacy bootstrap recipes are unaffected: their raw adapters explicitly require their already-validated discount and projection bindings. They do not accept a new external role silently.

## Validation

The ordinary unit suite constructs an independent QuantLib OIS curve for 1Y/5Y/10Y quotes of 3%/4.5%/5%, with external discount rates 0.5% and 12%, and independently compares every node across the ordinary evidence, live cashflow, selected ORE XML and CCS raw recipe routes. It also checks that each cashflow really uses the external discount factor and that the source quote PV closes.

A fresh native C++ ORE run on a modified synthetic raw EUR OIS fixture used the same quote strip and independent external curve while moving the payment lag to two days, omitting EOM, and supplying a different fixed calendar and a rate cutoff of seven. The native helper's *actual* schedule and economics were used, not a reconstructed idealized convention.

| External discount zero quote | INGOT 10Y discount factor | Native report 10Y factor |
|---:|---:|---:|
| 0.5% | 0.608907102814 | 0.60890710 |
| 12% | 0.595341659500 | 0.59534166 |

Across both source variants, all six native pillar keys matched (maximum reported discount-factor error 3.03e-9, within native eight-decimal precision). All 64 live cashflow keys and accrual/payment dates matched; maximum amount difference 4.44e-10, maximum cashflow discount-factor difference 4.24e-11. The independent native executable is ORE source pin bf423b2; no native runtime dependency is introduced.

Reproduce with the optional native validation harness:

    python scripts/validate_source_ois_discount_roles.py \
        --ore /path/to/native/ore --workspace /tmp/ois-source-validation

The harness stages independent copies of the repository's synthetic raw fixture and never alters its checked-in source files or published outputs.
