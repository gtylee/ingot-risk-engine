"""Role-aware ORE offsets transferred from coarse scenario curves to fine markets.

ORE's spreaded calibration/post-processing structures and its non-spreaded
pricing structures can have different date grids.  This module records the
ratio between those structures at the coarse dates and applies that ratio to
the selected fine source curve.  Bindings include the ORE role and market key:
the same physical reference may intentionally be selected as both a discount
and an index curve, with different offsets.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import exp, isfinite, log
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import QuantLib as ql

from ingot.sensitivity.types import UnsupportedSensitivityError


OffsetKind = Literal["discount", "survival"]


@dataclass(frozen=True, slots=True)
class OreOffsetCurve:
    """One selected ORE curve-role offset on its coarse scenario grid.

    ``log_ratios`` are log(spreaded DF / source DF), or log(spreaded
    survival / source survival).  ``times`` use the selected term structure's
    own day counter and must start at as-of with a unit ratio.
    """

    role: str
    market_key: str
    object_reference: str
    kind: OffsetKind
    dates: tuple[date, ...]
    times: tuple[float, ...]
    log_ratios: tuple[float, ...]

    def __post_init__(self) -> None:
        dates, times, ratios = tuple(self.dates), tuple(self.times), tuple(self.log_ratios)
        if (not self.role or not self.market_key or not self.object_reference
                or self.kind not in {"discount", "survival"}
                or (self.role == "DefaultCurves" and self.kind != "survival")
                or (self.role in {"DiscountingCurves", "IndexForwardingCurves"}
                    and self.kind != "discount")
                or len(dates) < 2 or len(times) != len(dates) or len(ratios) != len(dates)
                or any(isinstance(day, datetime) or not isinstance(day, date) for day in dates)
                or any(not isfinite(value) for value in (*times, *ratios))
                or times[0] != 0.0 or abs(ratios[0]) > 1e-14
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or any(right <= left for left, right in zip(times, times[1:]))):
            raise ValueError("invalid ORE offset curve binding or coarse grid")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "log_ratios", ratios)

    @property
    def binding(self) -> tuple[str, str, str]:
        return self.role, self.market_key, self.object_reference

    @classmethod
    def from_term_structures(
        cls, *, role: str, market_key: str, object_reference: str,
        kind: OffsetKind, dates: Sequence[date], times: Sequence[float],
        source_curve, spreaded_curve,
    ) -> "OreOffsetCurve":
        """Sample an ORE spreaded structure relative to its source structure."""
        ordered_dates, ordered_times = tuple(dates), tuple(times)
        if len(ordered_dates) != len(ordered_times):
            raise UnsupportedSensitivityError("ORE coarse curve dates and times differ")
        ratios = []
        for day in ordered_dates:
            qdate = _qdate(day)
            try:
                if kind == "discount":
                    source = float(source_curve.discount(qdate))
                    spreaded = float(spreaded_curve.discount(qdate))
                elif kind == "survival":
                    source = float(source_curve.survivalProbability(qdate))
                    spreaded = float(spreaded_curve.survivalProbability(qdate))
                else:
                    raise UnsupportedSensitivityError("unsupported ORE offset curve kind")
            except (AttributeError, RuntimeError, TypeError) as exc:
                raise UnsupportedSensitivityError(
                    "ORE source and spreaded structures do not support the selected curve kind") from exc
            if (not isfinite(source) or not isfinite(spreaded)
                    or source <= 0.0 or spreaded <= 0.0):
                raise UnsupportedSensitivityError("ORE offset source values must be positive and finite")
            ratios.append(log(spreaded / source))
        # Exact as-of structures must have ratio one; do not normalize a
        # non-unit offset because it usually means the wrong source role.
        return cls(role, market_key, object_reference, kind, ordered_dates,
                   ordered_times, tuple(ratios))

    def log_ratio_at(self, time: float) -> float:
        """Interpolate log discount/survival ratios; credit extrapolates FlatZero."""
        value = float(time)
        if not isfinite(value) or value < 0:
            raise UnsupportedSensitivityError("ORE offset query time must be finite and nonnegative")
        if value == 0.0:
            return 0.0
        for index, upper in enumerate(self.times[1:], start=1):
            if value <= upper:
                lower = self.times[index - 1]
                weight = (value - lower) / (upper - lower)
                return self.log_ratios[index - 1] + weight * (
                    self.log_ratios[index] - self.log_ratios[index - 1])
        if self.kind == "survival":
            # FlatZero on the credit spread means the last zero spread, not a
            # flat survival ratio, continues beyond the final coarse pillar.
            return value * self.log_ratios[-1] / self.times[-1]
        # The rate offset follows the final coarse log-DF slope (FlatForward).
        slope = (self.log_ratios[-1] - self.log_ratios[-2]) / (
            self.times[-1] - self.times[-2])
        return self.log_ratios[-1] + slope * (value - self.times[-1])

    def ratio_at(self, time: float) -> float:
        try:
            result = exp(self.log_ratio_at(time))
        except OverflowError as exc:
            raise UnsupportedSensitivityError("ORE offset ratio is outside its finite range") from exc
        if not isfinite(result) or result <= 0.0:
            raise UnsupportedSensitivityError("ORE offset ratio is outside its positive finite range")
        return result

    def apply(self, base_values: Sequence[float], times: Sequence[float]) -> tuple[float, ...]:
        """Apply this selected offset to source DFs/survivals on a fine grid."""
        values, axis = tuple(float(value) for value in base_values), tuple(float(t) for t in times)
        if (len(values) != len(axis) or not values
                or any(not isfinite(value) or value <= 0.0 for value in values)
                or any(not isfinite(time) or time < 0.0 for time in axis)
                or any(right <= left for left, right in zip(axis, axis[1:]))):
            raise UnsupportedSensitivityError("ORE fine curve values and clock are invalid")
        result = tuple(base * self.ratio_at(time) for base, time in zip(values, axis, strict=True))
        if any(not isfinite(value) or value <= 0.0 for value in result):
            raise UnsupportedSensitivityError("ORE fine-grid offset values are outside their finite range")
        return result

    def materialize_discount_curve(self, source_curve, fine_dates: Sequence[date], *,
                                   calendar: ql.Calendar | None = None):
        """Apply this coarse DF ratio to a caller-supplied fine pricing grid."""
        if self.kind != "discount":
            raise UnsupportedSensitivityError("only discount offsets materialize as yield curves")
        try:
            reference = source_curve.referenceDate()
            source_asof = date(reference.year(), reference.month(), reference.dayOfMonth())
            maximum = source_curve.maxDate()
            allow_extrapolation = bool(source_curve.allowsExtrapolation())
            day_counter = source_curve.dayCounter()
            source_nodes = tuple(source_curve.dates())
        except (AttributeError, RuntimeError) as exc:
            raise UnsupportedSensitivityError("ORE fine source is not a dated yield term structure") from exc
        node_dates = tuple(date(node.year(), node.month(), node.dayOfMonth())
                           for node in source_nodes)
        dates = tuple(sorted(set((*fine_dates, *self.dates, *node_dates))))
        if (source_asof != self.dates[0] or len(dates) < 2 or dates[0] != source_asof
                or any(isinstance(day, datetime) or not isinstance(day, date) for day in dates)
                or any(right <= left for left, right in zip(dates, dates[1:]))):
            raise UnsupportedSensitivityError("ORE fine dates differ from the selected source curve")
        qdates = tuple(_qdate(day) for day in dates)
        if qdates[-1] > maximum and not allow_extrapolation:
            raise UnsupportedSensitivityError("ORE fine pricing grid exceeds source curve horizon")
        times = tuple(float(day_counter.yearFraction(qdates[0], day)) for day in qdates)
        if times[0] != 0.0 or any(right <= left for left, right in zip(times, times[1:])):
            raise UnsupportedSensitivityError("ORE fine pricing dates have an invalid source clock")
        source_values = tuple(float(source_curve.discount(day, allow_extrapolation)) for day in qdates)
        values = self.apply(source_values, times)
        curve = ql.DiscountCurve(
            list(qdates), [1.0, *values[1:]], day_counter,
            calendar if calendar is not None else ql.TARGET(),
        )
        if allow_extrapolation:
            curve.enableExtrapolation()
        return curve


@dataclass(frozen=True, slots=True)
class OreOffsetMarketState:
    """Immutable, explicitly role-bound collection of ORE curve offsets."""

    asof: date
    curves: Mapping[tuple[str, str, str], OreOffsetCurve]

    def __post_init__(self) -> None:
        curves = dict(self.curves)
        if (isinstance(self.asof, datetime) or not isinstance(self.asof, date) or not curves
                or any(key != value.binding or value.dates[0] != self.asof
                       for key, value in curves.items())):
            raise ValueError("ORE offset state requires complete as-of-bound curve keys")
        object.__setattr__(self, "curves", MappingProxyType(curves))

    @classmethod
    def from_curves(cls, asof: date, curves: Sequence[OreOffsetCurve]) -> "OreOffsetMarketState":
        items = tuple(curves)
        by_key = {item.binding: item for item in items}
        if len(by_key) != len(items):
            raise UnsupportedSensitivityError("duplicate role-bound ORE offset curve")
        return cls(asof, by_key)

    def curve(self, *, role: str, market_key: str, object_reference: str) -> OreOffsetCurve:
        try:
            return self.curves[(role, market_key, object_reference)]
        except KeyError as exc:
            raise UnsupportedSensitivityError(
                f"selected ORE offset is absent for {role}/{market_key}/{object_reference}") from exc

    def apply(self, *, role: str, market_key: str, object_reference: str,
              base_values: Sequence[float], times: Sequence[float]) -> tuple[float, ...]:
        return self.curve(role=role, market_key=market_key,
                          object_reference=object_reference).apply(base_values, times)


__all__ = ["OreOffsetCurve", "OreOffsetMarketState"]


def _qdate(value: date):
    import QuantLib as ql
    return ql.Date(value.day, value.month, value.year)
