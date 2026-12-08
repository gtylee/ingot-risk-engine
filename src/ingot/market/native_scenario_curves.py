"""Exact dated native log-linear curves on a separately selected process clock."""
from __future__ import annotations

from bisect import bisect_left
from datetime import date
from math import exp, log

from ingot.cashflows.ore_swap import _discount
from ingot.cashflows.ql_evaluation import DatedDiscountCurveInput
from ingot.conventions.daycounts import year_fraction, day_counter
from ingot.curve_views import ContinuousCurveView
from ingot.scenario_identity import canonical_day_counter


def process_time(clock: str, asof: date, day: date) -> float:
    if day == asof:
        return 0.0
    return year_fraction(clock, asof, day)


class NativeScenarioCurve:
    """Source clock metadata, exact dated discounts, and process-coordinate queries.

    The two clocks are explicit. Process times map to calendar dates, not to
    the unrelated numeric coordinate of the source term structure. For ISDA
    the year boundaries preserve date-linear log interpolation across leap
    years. No market quote is reconstructed from an unrelated grid sample.
    """

    def __init__(self, curve: DatedDiscountCurveInput, process_clock: str, through: date):
        self.reference_date = curve.reference_date
        self.day_counter = canonical_day_counter(curve.day_count)
        self.process_clock = process_clock
        self.provenance = f"native:{curve.source_identity};process-clock:{process_clock}"
        self.interpolation = "LogLinearDiscount"
        self.extrapolation_policy = "flat_forward" if curve.extrapolation else "bounded"
        self._source = curve
        if day_counter(process_clock).name() not in (
            "Actual/360", "Actual/365 (Fixed)", "Actual/Actual (ISDA)"
        ):
            raise ValueError("native LGM supports additive actual-day process clocks")
        end = max(curve.knots[-1][0], through)
        if end > curve.knots[-1][0] and not curve.extrapolation:
            raise ValueError(f"scenario horizon exceeds curve {curve.source_id!r}")
        dates = {day for day, _ in curve.knots}
        dates.add(end)
        if day_counter(process_clock).name() == "Actual/Actual (ISDA)":
            dates.update(date(year, 1, 1) for year in range(self.reference_date.year + 1, end.year + 1))
        nodes = tuple((self.time_from_date(day), self.discount_at_date(day)) for day in sorted(dates))
        self.horizon = nodes[-1][0]
        self.interpolation_knots = nodes
        times, dfs = zip(*nodes)
        logs = tuple(log(value) for value in dfs)

        def discount(time):
            right = bisect_left(times, time)
            if right < len(times) and times[right] == time:
                return dfs[right]
            left = right - 1
            return exp(logs[left] + (logs[right] - logs[left]) *
                       (time - times[left]) / (times[right] - times[left]))

        self._continuous = ContinuousCurveView(
            self.reference_date, process_clock, self.interpolation, self.horizon,
            self.provenance, self.time_from_date, discount, nodes, self.extrapolation_policy)

    def time_from_date(self, day: date) -> float:
        return process_time(self.process_clock, self.reference_date, day)

    def discount_at_date(self, day: date) -> float:
        return _discount(self._source, day)

    def discount(self, time: float) -> float:
        return self._continuous.discount(time)

    def instantaneous_forward(self, time: float) -> float:
        return self._continuous.instantaneous_forward(time)
