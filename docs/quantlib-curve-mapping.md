# QuantLib curve mapping

`build_quantlib_curve_mapping()` freezes supported QuantLib yield curves into
role-bound INGOT model-clock views. The snapshot keeps the source reference
date, day count, interpolation family, calendar metadata, curve values,
explicit jump factors, extrapolation decision, source identity and explicit `discount` or
`projection` role. It evaluates from a detached QuantLib curve reconstructed
from scalar values, so later QuoteHandle changes cannot alter an existing
view. `assert_source_unchanged()` lets a caller reject a source that has
changed since the snapshot was made.

## Supported forms

| QuantLib source | Frozen values | Reconstructed interpolation |
| --- | --- | --- |
| `DiscountCurve`, `PiecewiseLogLinearDiscount` | Dated discount factors | Log-linear discount factors |
| `ZeroCurve`, `PiecewiseLinearZero` | Dated continuous zero rates | Linear zero rates |
| `LogCubicDiscountCurve`, `PiecewiseLogCubicDiscount` | Dated discount factors | `LogNaturalCubic`, `LogFinancialCubic`, `LogCubicSpline`, or `MonotonicLogCubicSpline` |
| `CubicZeroCurve`, `PiecewiseCubicZero` | Dated continuous zero rates | `NaturalCubic`, `FinancialCubic`, `Hermite`, or `CubicSpline` |
| `LinearForwardCurve`, `PiecewiseLinearForward` | Dated instantaneous forward rates | Linear forward rates |
| `CubicForwardCurve` | Dated instantaneous forward rates | `NaturalCubic`, `FinancialCubic`, `Hermite`, or `CubicSpline` |
| `FlatForward` | Current scalar forward rate, compounding and frequency | Flat forward with the same compounding and frequency |

The cubic forms require an explicit `interpolation_method` from the supported
set above because QuantLib 1.44 does not expose the configured cubic boundary
conditions on an existing curve. These method names use the constructor
settings selected by pinned ORE Engine `bf423b2b` `yieldcurve.cpp`; the
reconstructed QuantLib interpolator is built with those same settings and is
checked against the source curve before use. The mapper supports only the
listed source-variable pairs; a curve built with a different variable or a
QuantLib interpolation type without a matching constructor fails closed.

Node-based curves require an explicit `jump_factors` argument because the
installed QuantLib Python binding does not expose the source jump dates. Pass
`()` only when the source configuration confirms there are no jumps. Otherwise
pass the ordered `(date, factor)` pairs from the source configuration. The
mapper reconstructs those jumps as detached scalar quotes and checks effective
discounts one day before, on, and one day after each supplied jump date. If the
source jump metadata is unavailable, mapping fails closed.

Discount queries remain valid at and around a mapped jump. Continuous
instantaneous-forward queries fail closed for a view whose horizon contains a
jump, and curve fingerprinting (the model-clock simulation boundary) fails
through the same guard. The finite-difference forward estimate cannot cross a
discontinuous discount factor; simulation needs a discrete jump treatment
before those curves can be used for paths.

Zero-rate values are never interpreted as discount factors. The mapping
preserves the source day count for date evaluation and uses ACT/365F as the
separate simulation clock. Only ACT/360 and ACT/365F source clocks are
currently supported.

## Extrapolation

The requested `through_date` always bounds the resulting view. By default,
`allow_extrapolation=None` preserves QuantLib's `allowsExtrapolation()` flag;
mapping beyond `maxDate()` then fails if that flag is off. A caller can pass
`allow_extrapolation=True` to explicitly authorize the fixed-form source
extrapolation through that horizon, or `False` to bound a source that had
extrapolation enabled. The chosen policy is stored on the curve view and
included in its fingerprint.

The older `build_two_node_quantlib_model_view()` remains the active bounded
MinimalSetup adapter entrypoint. It requires the caller to state the curve
role and jump metadata; its explicit horizon preserves the previous behavior
of extrapolating through that date. New adapters should use the role-bound
mapping API and choose the extrapolation policy explicitly.

## Closed scope

Forward-rate node curves other than the listed linear and cubic forms,
spreaded/ratio/composite term structures, unknown curve subclasses, and source
clocks outside ACT/360 and ACT/365F fail closed. The shared model-clock view
currently converts source date times exactly only for ACT/360 and ACT/365F;
it does not approximate nonlinear clocks such as Actual/Actual by a constant
scale. In particular, QuantLib 1.44's available Python constructors do not
provide every ORE combination (for example, non-log cubic discount or log
cubic zero nodes) as a matching detached curve class.
The mapper checks reconstructed values at source nodes, interval interiors,
supplied jump boundaries, and a deterministic interior grid before binding the view. This supports the
listed QuantLib representations; it is not a general parser for every ORE
curve configuration. ORE configuration remains the source for the selected
curve role, interpolation and extrapolation settings. Existing ORE market
profiles such as the Exposure EUR1D curve specify log-linear discount-factor
interpolation; the relevant source-bound market docs record those details.

At pinned ORE Engine revision `bf423b2b`, `YieldCurveConfig` reads
`InterpolationVariable`, `InterpolationMethod`, `Extrapolation` and
`ExtrapolationMethod` from the source configuration. The native builder has
additional interpolation families and defaults to Discount/LogLinear and
ContinuousForward extrapolation when those fields are omitted. This mapper
does not infer those choices from currency or source names; an adapter must
select a compatible QuantLib curve form and supply any known jump factors.

Focused tests compare multi-node discount, zero, cubic-discount, cubic-zero,
linear-forward and cubic-forward curves, bootstrapped piecewise curves, flat
forwards, random off-node dates and times, negative rates, discount/forward extrapolation,
forward boundary behavior, role identity, quote mutation, and rejection of
unsupported composite curves and implicit extrapolation.
