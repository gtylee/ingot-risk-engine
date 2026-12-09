"""Positive normal-model time value, independent of a pricing-engine wrapper.

Prices are in underlying units (before annuity, notional or discounting).
Separating intrinsic and the OTM time value guarantees a common time-value
calculation on the call and put sides, including negative forwards/strikes.
"""
from __future__ import annotations

from math import erfc, exp, isfinite, log, pi, sqrt

import numpy as np

_SQRT_TWO = sqrt(2.0)
_SQRT_TWO_PI = sqrt(2.0 * pi)
_LOG_SQRT_TWO_PI = log(_SQRT_TWO_PI)
_TAIL_START = 12.0


def _tail_coefficients() -> tuple[float, ...]:
    # For x >= 12, the normalized integral is
    # I(x) = integral_0^inf y exp(-y - y^2/(2*x^2)) dy.
    # Taylor's alternating remainder for exp(-u), integrated against y*exp(-y),
    # bounds the error after terms n=0..15 by 33!!/x^32 <= 1.86e-16.
    values = [1.0]
    for n in range(1, 16):
        values.append(-(2 * n + 1) * values[-1])
    return tuple(values)


_TAIL_COEFFICIENTS = _tail_coefficients()


def _tail_polynomial(inverse_square):
    """Evaluate I(x) via the proven bounded remainder; scalar or ndarray."""
    value = _TAIL_COEFFICIENTS[-1]
    for coefficient in reversed(_TAIL_COEFFICIENTS[:-1]):
        value = coefficient + inverse_square * value
    return value


def _regular_time_value(x, stddev, *, exp_fn, erfc_fn):
    return stddev * (exp_fn(-0.5 * x * x) / _SQRT_TWO_PI
                     - x * (0.5 * erfc_fn(x / _SQRT_TWO)))


def _deep_time_value(x, stddev, *, exp_fn, log_fn):
    polynomial = _tail_polynomial((1.0 / x) ** 2)
    return exp_fn(log_fn(stddev) - 0.5 * x * x - _LOG_SQRT_TWO_PI
                  - 2.0 * log_fn(x) + log_fn(polynomial))


def _scalar_time_value(moneyness: float, stddev: float) -> float:
    x = abs(moneyness) / stddev
    if x < _TAIL_START:
        # Evaluate the out-of-the-money tail directly, never 1-CDF.
        return _regular_time_value(x, stddev, exp_fn=exp, erfc_fn=erfc)
    # The exact OTM premium is stddev * phi(x)/x^2 * I(x).
    # Combine scale and density before exponentiation, avoiding premature
    # underflow if the normal density alone falls below floating precision.
    return _deep_time_value(x, stddev, exp_fn=exp, log_fn=log)


def _array_erfc(values):
    return np.fromiter((erfc(float(z)) for z in values.flat), dtype=float,
                       count=values.size).reshape(values.shape)


def bachelier_unit_value(forward, strike: float, stddev: float, call: bool):
    """Normal call/put price for a scalar or array of finite forwards.

    A zero standard deviation gives intrinsic. Otherwise compute the same
    strictly positive mathematical time value for both sides, subject only to
    rounding/underflow in the representable result, and add signed intrinsic.
    """
    if not isfinite(strike) or not isfinite(stddev) or stddev < 0:
        raise ValueError("strike and nonnegative standard deviation must be finite")
    forward = np.asarray(forward, dtype=float)
    with np.errstate(over="ignore"):
        signed = forward - strike if call else strike - forward
    if not np.isfinite(signed).all():
        raise ValueError("forward and moneyness must be finite")
    if signed.ndim == 0:
        d = float(signed)
        return max(d, 0.0) + (_scalar_time_value(d, stddev) if stddev else 0.0)

    intrinsic = np.maximum(signed, 0.0)
    if stddev == 0.0 or not signed.size:
        return intrinsic
    with np.errstate(over="ignore"):
        x = np.abs(signed) / stddev
    regular = x < _TAIL_START
    premium = np.empty_like(x)
    moderate = x[regular]
    premium[regular] = _regular_time_value(moderate, stddev, exp_fn=np.exp,
                                           erfc_fn=_array_erfc)
    deep = x[~regular]
    if deep.size:
        with np.errstate(over="ignore", under="ignore"):
            premium[~regular] = _deep_time_value(deep, stddev, exp_fn=np.exp, log_fn=np.log)
    return intrinsic + premium


def bachelier_graph_value(forward, strike, stddev, call: bool, *, ops):
    """Strictly positive stddev graph on the same stable OTM time-value math.

    Safe inactive branch arguments avoid undefined derivatives spilling from
    ``where``. At ATM choose the positive signed branch; its intrinsic minus
    half-delta time value gives the smooth +/-0.5 option delta.
    """
    ops.validate(forward)
    ops.validate(strike)
    ops.validate_positive(stddev)
    signed = forward - strike if call else strike - forward
    positive = signed >= 0.0
    zero = ops.array(0.0)
    intrinsic = ops.where(positive, signed, zero)
    x = ops.where(positive, signed, -signed) / stddev
    ops.validate(x)
    regular = x < _TAIL_START
    mild = ops.where(regular, x, zero)
    deep = ops.where(regular, ops.array(_TAIL_START), x)
    # The asymptotic branch uses the same coefficients and log-domain
    # scaling as the existing production tail kernel.
    a = _regular_time_value(mild, stddev, exp_fn=ops.exp, erfc_fn=ops.erfc)
    b = _deep_time_value(deep, stddev, exp_fn=ops.exp, log_fn=ops.log)
    premium = ops.where(regular, a, b)
    ops.validate_nonnegative(premium)
    result = intrinsic + premium
    ops.validate(result)
    return result
