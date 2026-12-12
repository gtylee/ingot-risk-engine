"""Resolved optionlet surface, interpolation and market container."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime
from math import isfinite
from types import MappingProxyType
from typing import Mapping
import QuantLib as ql
from ingot.errors import UnsupportedInputError
from .conventions import _qldate


@dataclass(frozen=True, slots=True)
class OptionletSurface:
    index: str
    fixing_dates: tuple[date, ...]
    fixing_times: tuple[float, ...]
    strikes: tuple[tuple[float, ...], ...]
    volatilities: tuple[tuple[float, ...], ...]
    quote_ids: tuple[tuple[str, ...], ...]
    term_expiry_dates: tuple[date, ...]
    term_quote_ids: tuple[tuple[tuple[float, str], ...], ...]
    provenance: str
    _adapter: object
    day_counter: str = "A365F"
    allow_extrapolation: bool = False
    calibration_quote_ids: tuple[str, ...] = ()
    volatility_type: str = "Normal"
    displacement: float = 0.0

    def __post_init__(self) -> None:
        if (self.volatility_type not in {"Normal", "Lognormal", "ShiftedLognormal"}
                or not isfinite(self.displacement) or self.displacement < 0
                or (self.volatility_type != "ShiftedLognormal" and self.displacement != 0)):
            raise ValueError("invalid optionlet volatility convention/displacement")
        if not isinstance(self.index, str) or not self.index.strip():
            raise ValueError("surface index must be non-empty")
        object.__setattr__(self, "index", self.index.strip().upper())
        if type(self.allow_extrapolation) is not bool:
            raise ValueError("optionlet extrapolation must be explicit")
        n = len(self.fixing_dates)
        if not n or not (len(self.fixing_times) == len(self.strikes) == len(self.volatilities) == len(self.quote_ids) == n):
            raise ValueError("optionlet surface rows must be non-empty and have matching lengths")
        if any(len(k) != len(v) or len(k) == 0 for k, v in zip(self.strikes, self.volatilities)):
            raise ValueError("each optionlet row must have matching non-empty strikes and vols")
        if any(tuple(sorted(k)) != k or len(set(k)) != len(k) for k in self.strikes):
            raise ValueError("optionlet strikes must be strictly increasing")
        if any(len(qids) != len(strikes) for qids, strikes in zip(self.quote_ids, self.strikes)):
            raise ValueError("optionlet quote provenance must match strike rows")
        if any(not isfinite(t) for t in self.fixing_times) or any(b <= a for a, b in zip(self.fixing_times, self.fixing_times[1:])):
            raise ValueError("optionlet fixing times must be finite and strictly increasing")
        if any(b <= a for a, b in zip(self.fixing_dates, self.fixing_dates[1:])):
            raise ValueError("optionlet fixing dates must be strictly increasing")
        if len(self.term_expiry_dates) != len(self.term_quote_ids):
            raise ValueError("term quote provenance must match expiry dates")
        if any(not isfinite(v) or v < 0 for row in self.volatilities for v in row):
            raise ValueError("optionlet vols must be finite and non-negative")

    @property
    def calibration_input_quote_ids(self) -> tuple[str, ...]:
        """Complete conservative input identity, including displacement quotes.

        This is the input universe of the calibrated surface, not a claim that
        each input changes every output node. An exact per-node sensitivity
        graph would need independent perturb-and-recalibration receipts.
        """
        return tuple(dict.fromkeys((
            *(quote_id for row in self.term_quote_ids for _, quote_id in row),
            *self.calibration_quote_ids,
        )))

    def source_quote_ids(self, fixing_date: date, strike: float) -> tuple[str, ...]:
        """Select indicative nearby source labels, not full bootstrap dependencies."""
        if not self.term_expiry_dates:
            return ()
        expiry_ix = min(range(len(self.term_expiry_dates)),
                        key=lambda i: abs((self.term_expiry_dates[i] - fixing_date).days))
        row = self.term_quote_ids[expiry_ix]
        if not row:
            return ()
        for node_strike, quote_id in row:
            if abs(node_strike - strike) <= 1e-14:
                return (quote_id, *self.calibration_quote_ids)
        for (low_strike, low_id), (high_strike, high_id) in zip(row, row[1:]):
            if low_strike < strike < high_strike:
                return (low_id, high_id, *self.calibration_quote_ids)
        nearest = min(row, key=lambda pair: abs(pair[0] - strike))
        return (nearest[1], *self.calibration_quote_ids)

    def volatility(self, fixing_date: date, strike: float) -> float:
        """Query stripped vol; extrapolate only for an explicitly bound source."""
        if isinstance(fixing_date, datetime) or not isinstance(fixing_date, date):
            raise ValueError("fixing_date must be a calendar date")
        if not isfinite(strike):
            raise ValueError("strike must be finite")
        if not self.allow_extrapolation and (fixing_date < self.fixing_dates[0] or fixing_date > self.fixing_dates[-1]):
            raise UnsupportedInputError(f"fixing date {fixing_date} is outside calibrated optionlet dates for {self.index}")
        hi = next((i for i, node in enumerate(self.fixing_dates) if node >= fixing_date), len(self.fixing_dates) - 1)
        lo = max(0, hi - 1)
        strike_min = max(self.strikes[lo][0], self.strikes[hi][0])
        strike_max = min(self.strikes[lo][-1], self.strikes[hi][-1])
        if not self.allow_extrapolation and (strike < strike_min - 1e-14 or strike > strike_max + 1e-14):
            raise UnsupportedInputError(f"strike {strike:g} is outside calibrated optionlet range for {self.index} on {fixing_date}")
        try:
            kwargs = {"extrapolate": True} if self.allow_extrapolation else {}
            value = float(self._adapter.volatility(_qldate(fixing_date), float(strike), **kwargs))
        except UnsupportedInputError:
            raise
        except Exception as exc:
            raise UnsupportedInputError(f"cannot interpolate calibrated optionlet for {self.index} on {fixing_date}") from exc
        if not isfinite(value) or value < 0:
            raise ValueError("interpolated optionlet volatility is invalid")
        return value


    def volatility_at_time(self, fixing_time: float, strike: float) -> float:
        """Query this source surface by an explicit time on its volatility clock."""
        if not isfinite(fixing_time) or fixing_time < 0 or not isfinite(strike):
            raise ValueError("optionlet time and strike must be finite, with nonnegative time")
        if not self.allow_extrapolation:
            if not self.fixing_times[0] <= fixing_time <= self.fixing_times[-1]:
                raise UnsupportedInputError(f"fixing time {fixing_time:g} is outside calibrated optionlet times for {self.index}")
            hi = next(i for i, node in enumerate(self.fixing_times) if node >= fixing_time)
            lo = max(0, hi - 1)
            if not max(self.strikes[lo][0], self.strikes[hi][0]) <= strike <= min(
                    self.strikes[lo][-1], self.strikes[hi][-1]):
                raise UnsupportedInputError(f"strike {strike:g} is outside calibrated optionlet range for {self.index}")
        value = float(self._adapter.volatility_at_time(
            fixing_time, strike, extrapolate=self.allow_extrapolation))
        if not isfinite(value) or value < 0:
            raise ValueError("interpolated optionlet volatility is invalid")
        return value


@dataclass(frozen=True, slots=True)
class NormalOptionletSurface(OptionletSurface):
    """Explicit normal-only surface for scoped path-risk and exposure adapters."""
    volatility_type: str = field(default="Normal", init=False)
    displacement: float = field(default=0.0, init=False)


@dataclass(frozen=True, slots=True)
class CapFloorMarket:
    surfaces: Mapping[str, OptionletSurface]
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        normalized = {k.upper(): v for k, v in self.surfaces.items()}
        if any(not isinstance(v, OptionletSurface) or k != v.index for k, v in normalized.items()):
            raise ValueError("cap/floor market surfaces must be keyed by their normalized index")
        object.__setattr__(self, "surfaces", MappingProxyType(normalized))
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def surface(self, index: str) -> OptionletSurface:
        try:
            return self.surfaces[index.upper()]
        except KeyError as exc:
            raise UnsupportedInputError(f"no calibrated cap/floor surface for index {index!r}") from exc


@dataclass(frozen=True, slots=True)
class _LinearOptionletAdapter:
    """Native ORE's independent Linear/LinearFlat time and strike interpolators."""
    asof: ql.Date
    day_counter: ql.DayCounter
    fixing_dates: tuple[ql.Date, ...]
    strikes: tuple[float, ...]
    rows: tuple[tuple[float, ...], ...]

    time_flat: bool = True
    strike_flat: bool = True
    node_time_reference: ql.Date | None = None

    def volatility(self, fixing_date: ql.Date, strike: float, *, extrapolate=False) -> float:
        t = self.day_counter.yearFraction(self.asof, fixing_date)
        return self.volatility_at_time(t, strike, extrapolate=extrapolate)

    def volatility_at_time(self, t: float, strike: float, *, extrapolate=False) -> float:
        if t < 0:
            raise UnsupportedInputError("optionlet fixing date precedes surface reference date")
        times = tuple(self.day_counter.yearFraction(self.node_time_reference or self.asof, d) for d in self.fixing_dates)
        # QuantExt interpolates strike first at every fixing, then time.
        values = tuple(_linear_section(self.strikes, row, strike, self.strike_flat)
                       for row in self.rows)
        return _linear_section(times, values, t, self.time_flat)


def _linear_section(xs, ys, x, flat):
    if len(xs) == 1:
        return ys[0]
    if flat and x <= xs[0]:
        return ys[0]
    if flat and x >= xs[-1]:
        return ys[-1]
    hi = max(1, next((i for i,v in enumerate(xs) if v >= x), len(xs)-1))
    lo = hi-1
    w = (x-xs[lo])/(xs[hi]-xs[lo])
    return ys[lo]+w*(ys[hi]-ys[lo])
