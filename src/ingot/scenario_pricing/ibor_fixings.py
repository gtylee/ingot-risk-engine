"""Conditional Ibor fixings on LGM path states and resolved forwarding curves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from typing import Mapping, Protocol

import numpy as np
import QuantLib as ql

from ingot.simulation.lgm import LGM1F


class DatedDiscountCurve(Protocol):
    """Discount curve with an explicit date-to-model-time mapping."""

    reference_date: date
    day_counter: str

    def time_from_date(self, value: date) -> float: ...

    def discount(self, time: float) -> float: ...


@dataclass(frozen=True, slots=True)
class IborCurveBinding:
    """One named index paired with its resolved forwarding curve."""

    name: str
    index: ql.IborIndex
    forwarding_curve: DatedDiscountCurve

    def __post_init__(self) -> None:
        if (not self.name or not isinstance(self.index, ql.IborIndex)
                or not hasattr(self.forwarding_curve, "time_from_date")
                or not hasattr(self.forwarding_curve, "discount")):
            raise ValueError("Ibor fixing needs a name, resolved index and dated forwarding curve")


def conditional_ibor_fixings(
    model: LGM1F,
    *,
    asof: date,
    observation_dates: tuple[date, ...],
    state_paths: np.ndarray,
    index_curves: tuple[IborCurveBinding, ...],
) -> dict[str, np.ndarray]:
    """Project index fixings from LGM states using the forward-forward curve.

    The conditional discount ratio follows QuantExt's
    ``LgmImpliedYtsFwdFwdCorrected``: each resolved index curve is rolled to
    the observation date with the LGM conditional bond identity, then its
    fixing is ``(P(t,V)/P(t,M)-1)/tau``. Index calendars, value dates,
    maturities and accrual fractions come from the explicit QuantLib index.
    ``state_paths[i]`` is the factor state at ``observation_dates[i]``.
    """
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("fixing valuation date must be a calendar date")
    dates = tuple(observation_dates)
    if (not dates or any(isinstance(day, datetime) or not isinstance(day, date)
                         for day in dates)
            or any(day <= asof for day in dates)
            or any(right <= left for left, right in zip(dates, dates[1:]))):
        raise ValueError("fixing observation dates must increase after as-of")
    states = np.asarray(state_paths, dtype=float)
    if (states.ndim != 2 or states.shape[0] != len(dates) or states.shape[1] == 0
            or not np.isfinite(states).all()):
        raise ValueError("fixing states must be a finite [date,path] array on the observation grid")
    bindings = tuple(index_curves)
    if not bindings or any(not isinstance(binding, IborCurveBinding) for binding in bindings):
        raise ValueError("fixing bindings must be resolved index curves")
    names = tuple(binding.name for binding in bindings)
    if len(set(names)) != len(names):
        raise ValueError("fixing bindings must have unique names and resolved index curves")
    results: dict[str, np.ndarray] = {}
    for binding in bindings:
        curve = binding.forwarding_curve
        if curve.reference_date != asof:
            raise ValueError(f"{binding.name} curve reference date differs from as-of")
        origin = float(curve.time_from_date(asof))
        if not isfinite(origin) or abs(origin) > 1e-12:
            raise ValueError(f"{binding.name} curve date clock does not start at zero")
        values = np.empty(states.shape, dtype=float)
        for row, day in enumerate(dates):
            qday = ql.Date(day.day, day.month, day.year)
            fixing_date = binding.index.fixingCalendar().adjust(qday, ql.Following)
            value_date = binding.index.valueDate(fixing_date)
            maturity_date = binding.index.maturityDate(value_date)
            value_day = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
            maturity_day = date(maturity_date.year(), maturity_date.month(), maturity_date.dayOfMonth())
            accrual = float(binding.index.dayCounter().yearFraction(value_date, maturity_date))
            if value_day < day or maturity_day <= value_day or not isfinite(accrual) or accrual <= 0:
                raise ValueError(f"{binding.name} fixing period is invalid at {day}")
            t = float(curve.time_from_date(day))
            value_time = float(curve.time_from_date(value_day))
            maturity_time = float(curve.time_from_date(maturity_day))
            if (not all(isfinite(x) for x in (t, value_time, maturity_time))
                    or t < 0 or value_time < t or maturity_time <= value_time):
                raise ValueError(f"{binding.name} fixing dates are inconsistent with its curve clock")
            p_value = model.conditional_bond(t, value_time, states[row], curve)
            p_maturity = model.conditional_bond(t, maturity_time, states[row], curve)
            rates = (np.asarray(p_value, dtype=float) / np.asarray(p_maturity, dtype=float) - 1.0) / accrual
            if not np.isfinite(rates).all():
                raise ArithmeticError(f"{binding.name} conditional fixing is nonfinite at {day}")
            values[row] = rates
        values.setflags(write=False)
        results[binding.name] = values
    return results
