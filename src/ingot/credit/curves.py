"""Dated synthetic survival inputs; no CDS quote bootstrap or market lookup."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime
from math import exp, isfinite, log

from ingot.scenario_identity import canonical_day_counter


def _validate_nodes(obligor: str, reference_date: date, day_counter: str,
                    dates: tuple[date, ...], values: tuple[float, ...], provenance: str):
    if not isinstance(obligor, str) or not obligor.strip():
        raise ValueError("obligor is required")
    if isinstance(reference_date, datetime) or not isinstance(reference_date, date):
        raise ValueError("reference_date must be a date")
    clock = canonical_day_counter(day_counter)
    if clock not in ("ACT/365F", "ACT/360"):
        raise ValueError("only ACT/365F and ACT/360 synthetic credit time is supported")
    if (not dates or dates[0] != reference_date or len(dates) != len(values)
            or any(isinstance(d, datetime) or not isinstance(d, date) for d in dates)
            or any(a >= b for a, b in zip(dates, dates[1:]))):
        raise ValueError("credit nodes must start at reference date and increase strictly")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("credit node provenance is required")
    return clock


def _year_fraction(start: date, end: date, day_counter: str) -> float:
    return (end - start).days / (360.0 if day_counter == "ACT/360" else 365.0)


def _query_date(query: date, reference: date):
    if isinstance(query, datetime) or not isinstance(query, date) or query < reference:
        raise ValueError("survival query must be a date on or after reference date")


@dataclass(frozen=True)
class HazardRateNodes:
    """Annual continuous hazard, constant on [node_i,node_(i+1)).

    The final node's hazard is used only when extrapolation='flat_hazard'.
    """
    obligor: str
    reference_date: date
    day_counter: str
    dates: tuple[date, ...]
    rates: tuple[float, ...]
    extrapolation: str
    provenance: str
    interpolation: str = "piecewise_constant_forward"

    def __post_init__(self):
        dates, rates = tuple(self.dates), tuple(float(x) for x in self.rates)
        clock = _validate_nodes(self.obligor, self.reference_date, self.day_counter,
                                dates, rates, self.provenance)
        if self.interpolation != "piecewise_constant_forward" or self.extrapolation not in ("error", "flat_hazard"):
            raise ValueError("unsupported hazard interpolation or extrapolation policy")
        if any(not isfinite(x) or x < 0 for x in rates):
            raise ValueError("hazard rates must be finite and nonnegative")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "day_counter", clock)

    def survival(self, query: date) -> float:
        _query_date(query, self.reference_date)
        if query > self.dates[-1] and self.extrapolation == "error":
            raise ValueError("survival query exceeds hazard node horizon")
        integral = 0.0
        for i, start in enumerate(self.dates):
            if query <= start:
                break
            end = min(query, self.dates[i + 1]) if i + 1 < len(self.dates) else query
            integral += self.rates[i] * _year_fraction(start, end, self.day_counter)
            if query <= end:
                break
        return exp(-integral)


@dataclass(frozen=True)
class SurvivalProbabilityNodes:
    """Log-linear positive survival between explicit dated nodes."""
    obligor: str
    reference_date: date
    day_counter: str
    dates: tuple[date, ...]
    probabilities: tuple[float, ...]
    extrapolation: str
    provenance: str
    interpolation: str = "log_linear_survival"

    def __post_init__(self):
        dates, probs = tuple(self.dates), tuple(float(x) for x in self.probabilities)
        clock = _validate_nodes(self.obligor, self.reference_date, self.day_counter,
                                dates, probs, self.provenance)
        if self.interpolation != "log_linear_survival" or self.extrapolation != "error":
            raise ValueError("unsupported survival interpolation or extrapolation policy")
        if probs[0] != 1.0 or any(not isfinite(x) or not 0 < x <= 1 for x in probs) or any(a < b for a, b in zip(probs, probs[1:])):
            raise ValueError("survival nodes must start at one, be positive and non-increasing")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "probabilities", probs)
        object.__setattr__(self, "day_counter", clock)

    def survival(self, query: date) -> float:
        _query_date(query, self.reference_date)
        if query > self.dates[-1]:
            raise ValueError("survival query exceeds survival node horizon")
        i = bisect_right(self.dates, query) - 1
        if query == self.dates[i]:
            return self.probabilities[i]
        fraction = (query - self.dates[i]).days / (self.dates[i + 1] - self.dates[i]).days
        return exp((1 - fraction) * log(self.probabilities[i]) + fraction * log(self.probabilities[i + 1]))
