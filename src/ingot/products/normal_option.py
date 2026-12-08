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


def _scalar_time_value(moneyness: float, stddev: float) -> float:
    x = abs(moneyness) / stddev
    if x < _TAIL_START:
        # Evaluate the out-of-the-money tail directly, never 1-CDF.
        return stddev * (exp(-0.5 * x * x) / _SQRT_TWO_PI
                         - 0.5 * x * erfc(x / _SQRT_TWO))
    # The exact OTM premium is stddev * phi(x)/x^2 * I(x).
    # Combine scale and density before exponentiation, avoiding premature
    # underflow if the normal density alone falls below floating precision.
    polynomial = _tail_polynomial((1.0 / x) ** 2)
    return exp(log(stddev) - 0.5 * x * x - _LOG_SQRT_TWO_PI
               - 2.0 * log(x) + log(polynomial))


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
    survival = np.fromiter((0.5 * erfc(z / _SQRT_TWO) for z in moderate),
                           dtype=float, count=moderate.size)
    premium[regular] = stddev * (np.exp(-0.5 * moderate * moderate) / _SQRT_TWO_PI
                                - moderate * survival)
    deep = x[~regular]
    if deep.size:
        polynomial = _tail_polynomial((1.0 / deep) ** 2)
        with np.errstate(over="ignore", under="ignore"):
            premium[~regular] = np.exp(log(stddev) - 0.5 * deep * deep
                                       - _LOG_SQRT_TWO_PI - 2.0 * np.log(deep)
                                       + np.log(polynomial))
    return intrinsic + premium
