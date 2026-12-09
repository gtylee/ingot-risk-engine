"""Common positive shifted-forward Black time value and put/call parity."""
from math import erfc, exp, isfinite, log, log1p, pi, sqrt

_SQRT_TWO = sqrt(2.0)
_SQRT_TWO_PI = sqrt(2.0*pi)
_SMALL_STDDEV = 1e-4


def _black_terms(forward, strike, stddev, log_moneyness, *, erfc_fn, exp_fn, choose):
    # Both rates already include the explicitly selected displacement.
    mid = log_moneyness / stddev
    d1, d2 = mid + .5 * stddev, mid - .5 * stddev
    # Direct CDF tails, no subtracting survival probabilities from one.
    cdf_d1 = .5 * erfc_fn(-d1 / _SQRT_TWO)
    cdf_minus_d1 = .5 * erfc_fn(d1 / _SQRT_TWO)
    call = forward * cdf_d1 - .5 * strike * erfc_fn(-d2 / _SQRT_TWO)
    put = .5 * strike * erfc_fn(d2 / _SQRT_TWO) - forward * cdf_minus_d1
    # When the standard deviation is tiny, the two CDF terms can round
    # to the same value even at ATM. Integrate the density across the
    # small interval by Simpson's rule (error O(stddev**5)), instead of
    # subtracting rounded CDFs. This retains smooth ATM delta and vega.
    gap = stddev * (exp_fn(-.5*d1*d1) + 4*exp_fn(-.5*mid*mid)
                    + exp_fn(-.5*d2*d2)) / (6*_SQRT_TWO_PI)
    small_call = (forward-strike)*cdf_d1 + strike*gap
    small_put = (strike-forward)*cdf_minus_d1 + strike*gap
    return (choose(stddev < _SMALL_STDDEV, small_call, call),
            choose(stddev < _SMALL_STDDEV, small_put, put))


def black_scalar_value(forward: float, strike: float, stddev: float, call: bool) -> float:
    """Positive shifted inputs; zero stddev is the ordinary intrinsic value."""
    if (not all(isfinite(x) for x in (forward, strike, stddev))
            or min(forward, strike) <= 0 or stddev < 0):
        raise ValueError("Black inputs require positive shifted rates and nonnegative stddev")
    time_value = 0.0
    if stddev:
        ratio = (forward-strike) / strike
        log_moneyness = log1p(ratio) if abs(ratio) < .5 else log(forward)-log(strike)
        c, p = _black_terms(forward, strike, stddev, log_moneyness, erfc_fn=erfc,
                           exp_fn=exp, choose=lambda mask,a,b: a if mask else b)
        time_value = p if forward >= strike else c
        if time_value < 0 or not isfinite(time_value):
            raise ArithmeticError("Black OTM premium cannot be negative or nonfinite")
    return time_value + max(forward - strike if call else strike - forward, 0.0)


def black_graph_value(forward, strike, stddev, call: bool, *, ops):
    """Positive shifted inputs and positive volatility; preserve ATM gradients."""
    for value in (forward, strike, stddev):
        ops.validate_positive(value)
    relative = (forward-strike)/strike
    zero = ops.array(0.0)
    near = (relative > -.5) & (relative < .5)
    log_moneyness = ops.where(near, ops.log1p(ops.where(near, relative, zero)),
                              ops.log(forward)-ops.log(strike))
    c, p = _black_terms(forward, strike, stddev, log_moneyness,
                        erfc_fn=ops.erfc, exp_fn=ops.exp, choose=ops.where)
    above = forward >= strike
    time_value = ops.where(above, p, c)
    ops.validate_nonnegative(time_value)
    intrinsic = (ops.where(above, forward - strike, zero) if call
                 else ops.where(above, zero, strike - forward))
    total = time_value + intrinsic
    ops.validate(total)
    return total
