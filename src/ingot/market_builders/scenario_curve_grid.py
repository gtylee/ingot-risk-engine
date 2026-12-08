"""Sample a selected source curve onto a configured scenario market grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256

import QuantLib as ql
import numpy as np


_ORE_SCENARIO_DISCOUNT_FLOOR = 1e-5


@dataclass(frozen=True, slots=True)
class ScenarioCurveGrid:
    """Source-tenor discount nodes used by ORE's ScenarioSimMarket.

    This is separate from the full calibrated term structure: ORE samples the
    selected curve at configured tenors, then prices against a reconstructed
    curve using the configured interpolation and extrapolation methods.
    """

    tenors: tuple[str, ...]
    interpolation: str
    extrapolation: str
    source_sha256: str

    def __post_init__(self) -> None:
        tenors = tuple(str(value).strip().upper() for value in self.tenors)
        if (not tenors or len(tenors) != len(set(tenors))
                or any(not value for value in tenors)
                or self.interpolation != "LogLinear"
                or self.extrapolation != "FlatFwd"
                or len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("scenario curve grid requires supported source tenors and policies")
        periods = tuple(ql.Period(value) for value in tenors)
        if any(period.length() <= 0 for period in periods):
            raise ValueError("scenario curve grid tenors must be positive")
        object.__setattr__(self, "tenors", tenors)

    @property
    def digest(self) -> str:
        return sha256(repr((self.tenors, self.interpolation, self.extrapolation,
                            self.source_sha256,
                            _ORE_SCENARIO_DISCOUNT_FLOOR)).encode("utf-8")).hexdigest()

    def apply_moving_discount_floor(self, node_discounts: np.ndarray) -> np.ndarray:
        """Apply the pinned CrossAssetModelScenarioGenerator node floor.

        ORE applies ``max(discount, 0.00001)`` to each generated curve tenor
        before ScenarioSimMarket reconstructs the pathwise curve.
        """
        values = np.asarray(node_discounts, dtype=float)
        if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError("moving curve nodes must be finite non-negative discounts")
        result = np.maximum(values, _ORE_SCENARIO_DISCOUNT_FLOOR)
        result.setflags(write=False)
        return result

    def node_dates(self, asof: date) -> tuple[date, ...]:
        """Return the moving curve's valuation date and configured tenor dates."""
        ql_asof = ql.Date(asof.day, asof.month, asof.year)
        dates = (ql_asof, *(ql_asof + ql.Period(token) for token in self.tenors))
        if any(right <= left for left, right in zip(dates, dates[1:])):
            raise ValueError("scenario market grid tenor dates must strictly increase")
        return tuple(date(item.year(), item.month(), item.dayOfMonth()) for item in dates)

    def interpolate_moving_discounts(
        self,
        valuation_date: date,
        maturity_date: date,
        node_discounts: np.ndarray,
        day_counter: ql.DayCounter,
        *,
        asof: date,
        allow_extrapolation: bool,
    ) -> np.ndarray:
        """Interpolate pathwise discounts on a curve rebuilt at valuation date.

        Each row of ``node_discounts`` is ``P(t,t)`` followed by the model
        implied values at ``valuation_date + tenor``. ScenarioSimMarket
        creates its interpolation-time vector once from the initial as-of
        tenor dates; only the quotes and curve reference date move. Preserve
        that vector rather than recomputing the tenor year fractions at each
        scenario date (which changes month lengths and leap-year fractions).
        """
        dates = self.node_dates(valuation_date)
        values = np.asarray(node_discounts, dtype=float)
        if (values.ndim != 2 or values.shape[1] != len(dates)
                or not np.isfinite(values).all() or np.any(values <= 0.0)
                or not np.allclose(values[:, 0], 1.0, rtol=0.0, atol=1e-14)):
            raise ValueError("moving curve nodes must be a positive path-by-tenor discount matrix")
        if maturity_date < valuation_date or valuation_date < asof:
            raise ValueError("moving curve maturity must not precede its valuation date")
        ql_dates = tuple(ql.Date(day.day, day.month, day.year)
                         for day in self.node_dates(asof))
        times = np.asarray([float(day_counter.yearFraction(ql_dates[0], item))
                            for item in ql_dates], dtype=float)
        target = float(day_counter.yearFraction(
            ql.Date(valuation_date.day, valuation_date.month, valuation_date.year),
            ql.Date(maturity_date.day, maturity_date.month, maturity_date.year)))
        if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0)
                or not np.isfinite(target) or target < 0.0):
            raise ValueError("moving curve tenor coordinates must strictly increase")
        if target > times[-1] and not allow_extrapolation:
            raise ValueError("moving curve maturity is beyond its configured tenor horizon")
        if target >= times[-1]:
            left, right = len(times) - 2, len(times) - 1
        else:
            right = int(np.searchsorted(times, target, side="right"))
            left = max(0, right - 1)
        weight = (target - times[left]) / (times[right] - times[left])
        log_discounts = np.log(values)
        result = np.exp(log_discounts[:, left]
                        + weight * (log_discounts[:, right] - log_discounts[:, left]))
        if not np.isfinite(result).all() or np.any(result <= 0.0):
            raise ValueError("moving curve interpolation produced invalid discounts")
        result.setflags(write=False)
        return result

    def sample(self, curve: ql.YieldTermStructure, asof: date) -> ql.YieldTermStructure:
        """Return the log-linear curve reconstructed from ORE's sampled nodes."""
        if curve.referenceDate() != ql.Date(asof.day, asof.month, asof.year):
            raise ValueError("scenario grid and selected source curve reference dates differ")
        extrapolate = bool(curve.allowsExtrapolation())
        dates = [ql.Date(asof.day, asof.month, asof.year)]
        dates.extend(dates[0] + ql.Period(token) for token in self.tenors)
        if any(right <= left for left, right in zip(dates, dates[1:])):
            raise ValueError("scenario market grid tenor dates must strictly increase")
        discounts = [1.0]
        for value_date in dates[1:]:
            if value_date > curve.maxDate() and not extrapolate:
                raise ValueError("selected source curve does not cover a configured scenario tenor")
            discounts.append(float(curve.discount(value_date, extrapolate)))
        if any(not (value > 0.0) for value in discounts):
            raise ValueError("scenario market curve nodes must be positive")
        result = ql.DiscountCurve(dates, discounts, curve.dayCounter())
        if extrapolate:
            result.enableExtrapolation()
        return result


__all__ = ["ScenarioCurveGrid"]
