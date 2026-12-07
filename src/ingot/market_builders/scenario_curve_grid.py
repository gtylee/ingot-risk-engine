"""Sample a selected source curve onto a configured scenario market grid."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import QuantLib as ql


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
                            self.source_sha256)).encode("utf-8")).hexdigest()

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
