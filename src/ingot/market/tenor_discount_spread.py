"""ORE LogLinear/FlatZero scenario discount spread on a fixed receiver clock."""
from math import isfinite

import QuantLib as ql


class TenorDiscountSpread:
    """Multiply the reference curve by relative discount factor observations.

    The source grid includes the origin with factor one. Beyond the final
    tenor use its flat continuously compounded spread, subject to the
    reference curve's original extrapolation permissions.
    """

    def __init__(self, reference, dates, factors):
        dates, factors = tuple(dates), tuple(factors)
        if (len(dates) < 2 or len(dates) != len(factors)
                or dates[0] != reference.referenceDate() or factors[0] != 1.
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or any(not isfinite(x) or x <= 0 for x in factors)):
            raise ValueError("discount spread needs an ordered positive receiver grid including its origin")
        self._reference = reference
        self._counter = reference.dayCounter()
        times = tuple(self._counter.yearFraction(dates[0], day) for day in dates)
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("discount spread times must strictly increase on the receiver clock")
        self._horizon = times[-1]
        self._last = factors[-1]
        self._spread = ql.LogLinearInterpolation(list(times), list(factors))

    def discount(self, day):
        baseline = self._reference.discount(day)
        time = self._counter.yearFraction(self._reference.referenceDate(), day)
        spread = (self._spread(time) if time <= self._horizon
                  else self._last ** (time / self._horizon))
        return baseline * spread
