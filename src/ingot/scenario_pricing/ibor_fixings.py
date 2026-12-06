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


def _loglinear_flat_forward_discount(
    times: np.ndarray, log_discounts: np.ndarray, query_time: float,
) -> np.ndarray:
    """Interpolate sampled curve nodes in log discounts with flat-forward extension."""
    if not isfinite(query_time) or query_time < 0:
        raise ValueError("scenario-curve query time is invalid")
    if (times.ndim != 1 or log_discounts.ndim != 2
            or log_discounts.shape[0] != times.size or times.size < 2
            or not np.isfinite(times).all() or not np.isfinite(log_discounts).all()
            or times[0] != 0.0 or np.any(np.diff(times) <= 0)):
        raise ValueError("scenario-curve nodes are invalid")
    if query_time >= times[-1]:
        left = times.size - 2
        weight = (query_time - times[left]) / (times[-1] - times[left])
        log_value = log_discounts[left] + weight * (log_discounts[-1] - log_discounts[left])
    else:
        left = max(0, int(np.searchsorted(times, query_time, side="right")) - 1)
        weight = (query_time - times[left]) / (times[left + 1] - times[left])
        log_value = log_discounts[left] + weight * (
            log_discounts[left + 1] - log_discounts[left])
    result = np.exp(log_value)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ArithmeticError("scenario-curve discount is invalid")
    return result


def sampled_curve_ibor_fixing(
    model: LGM1F,
    binding: IborCurveBinding,
    *,
    asof: date,
    observation_date: date,
    state_paths: np.ndarray,
    tenor_periods: tuple[ql.Period, ...],
    curve_day_counter: ql.DayCounter,
    minimum_discount_factor: float = 1e-5,
) -> np.ndarray:
    """Project an index fixing from LGM discounts sampled on curve tenor nodes.

    Node coordinates are measured from as-of, while node discounts are measured
    from the observation date to observation-date-plus-tenor, matching a dynamic
    reference-date ScenarioSimMarket curve. Beyond the final node it extends
    the last log-discount slope (flat forward).
    The curve clock and model clock must agree with the explicitly supplied
    QuantLib day counter.
    """
    if (isinstance(asof, datetime) or not isinstance(asof, date)
            or isinstance(observation_date, datetime) or not isinstance(observation_date, date)
            or observation_date <= asof):
        raise ValueError("scenario fixing dates must be calendar dates after as-of")
    if not isinstance(curve_day_counter, ql.DayCounter):
        raise TypeError("sampled curve projection requires an explicit QuantLib day counter")
    if (not isfinite(minimum_discount_factor)
            or not 0 < minimum_discount_factor <= 1):
        raise ValueError("scenario-curve discount floor must be finite and in (0, 1]")
    periods = tuple(tenor_periods)
    if (not periods or any(not isinstance(period, ql.Period) or period.length() <= 0
                           for period in periods)):
        raise ValueError("scenario-curve tenors must be positive QuantLib periods")
    curve = binding.forwarding_curve
    if (curve.reference_date != asof or model.params.model_reference_date != asof
            or model.params.model_day_counter != curve.day_counter):
        raise ValueError("scenario curve and LGM reference date or model clock differ")
    state = np.asarray(state_paths, dtype=float)
    if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
        raise ValueError("scenario fixing states must be a finite path vector")

    qasof = ql.Date(asof.day, asof.month, asof.year)
    qdate = ql.Date(observation_date.day, observation_date.month, observation_date.year)
    valuation_time = float(curve.time_from_date(observation_date))
    counter_valuation_time = float(curve_day_counter.yearFraction(qasof, qdate))
    if (not isfinite(valuation_time) or valuation_time <= 0
            or abs(valuation_time - counter_valuation_time) > 1e-12):
        raise ValueError("scenario fixing date differs from the resolved model clock")

    node_dates = tuple(qasof + period for period in periods)
    curve_times = np.asarray([
        0.0,
        *(float(curve_day_counter.yearFraction(qasof, node_date)) for node_date in node_dates),
    ], dtype=float)
    resolved_curve_times = np.asarray([
        float(curve.time_from_date(date(
            node_date.year(), node_date.month(), node_date.dayOfMonth())))
        for node_date in node_dates
    ], dtype=float)
    relative_times = tuple(
        float(curve_day_counter.yearFraction(qdate, qdate + period)) for period in periods
    )
    if (not np.isfinite(curve_times).all() or np.any(np.diff(curve_times) <= 0)
            or not np.isfinite(resolved_curve_times).all()
            or not np.allclose(curve_times[1:], resolved_curve_times, rtol=0.0, atol=1e-12)
            or any(not isfinite(value) or value <= 0 for value in relative_times)):
        raise ValueError("scenario curve tenor dates are invalid on the resolved clock")

    node_discounts = [np.ones(state.size, dtype=float)]
    for relative_time in relative_times:
        discounts = np.asarray(model.conditional_bond(
            valuation_time, valuation_time + relative_time, state, curve), dtype=float)
        if not np.isfinite(discounts).all() or np.any(discounts <= 0):
            raise ArithmeticError("conditional scenario-curve node discount is invalid")
        node_discounts.append(np.maximum(discounts, minimum_discount_factor))
    log_discounts = np.log(np.vstack(node_discounts))

    fixing_date = binding.index.fixingCalendar().adjust(qdate, ql.Following)
    value_date = binding.index.valueDate(fixing_date)
    maturity_date = binding.index.maturityDate(value_date)
    accrual = float(binding.index.dayCounter().yearFraction(value_date, maturity_date))
    if maturity_date <= value_date or not isfinite(accrual) or accrual <= 0:
        raise ValueError(f"{binding.name} fixing period is invalid at {observation_date}")
    value_time = float(curve_day_counter.yearFraction(qdate, value_date))
    maturity_time = float(curve_day_counter.yearFraction(qdate, maturity_date))
    if (value_time < 0 or maturity_time <= value_time
            or not all(isfinite(value) for value in (value_time, maturity_time))):
        raise ValueError(f"{binding.name} fixing dates are inconsistent with its source clock")
    p_value = _loglinear_flat_forward_discount(curve_times, log_discounts, value_time)
    p_maturity = _loglinear_flat_forward_discount(curve_times, log_discounts, maturity_time)
    rates = (p_value / p_maturity - 1.0) / accrual
    if not np.isfinite(rates).all():
        raise ArithmeticError(f"{binding.name} scenario fixing is nonfinite at {observation_date}")
    rates.setflags(write=False)
    return rates
