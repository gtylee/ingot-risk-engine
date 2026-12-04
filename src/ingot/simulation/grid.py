"""Simulation date/time grids, seeded configuration, and process refinement."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from uuid import uuid4

import numpy as np

from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class SimulationGrid:
    """Paired calendar dates and model times with an explicit named clock.

    The coordinates are separate inputs: date ordering does not derive year
    fractions implicitly. The first point is model time zero and identifies
    the scenario identity's clock reference date.
    """
    calendar_dates: tuple[date, ...]
    model_times: tuple[float, ...]
    model_clock: str = "ACT/365F"

    def __post_init__(self):
        object.__setattr__(self, "calendar_dates", tuple(self.calendar_dates))
        object.__setattr__(self, "model_times", tuple(float(t) for t in self.model_times))
        if not self.model_clock or not self.model_clock.strip(): raise ValueError("model_clock must be named explicitly")
        object.__setattr__(self, "model_clock", canonical_day_counter(self.model_clock))
        if not self.calendar_dates or len(self.calendar_dates) != len(self.model_times): raise ValueError("calendar_dates and model_times must be non-empty and equal length")
        if any(isinstance(d, datetime) or not isinstance(d, date) for d in self.calendar_dates): raise ValueError("grid calendar entries must be dates")
        if any(b <= a for a,b in zip(self.calendar_dates, self.calendar_dates[1:])): raise ValueError("calendar dates must strictly increase")
        if any(not isfinite(t) or t < 0 for t in self.model_times) or any(b <= a for a,b in zip(self.model_times, self.model_times[1:])): raise ValueError("model times must be finite, non-negative and strictly increasing")
        if self.model_times[0] != 0: raise ValueError("first model time must be zero")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Reproducibility labels and measure restrictions for one simulation.

    A fixed seed/RNG reproduces draws; supply ``run_id`` when results must
    join through a stable identity across separately constructed objects.
    Empty IDs are generated uniquely.
    """
    paths: int
    seed: int
    base_currency: str
    measure_currency: str
    measure: str
    rng: str = "PCG64"
    antithetic: bool = False
    run_id: str = ""

    def __post_init__(self):
        if not isinstance(self.paths, int) or self.paths <= 0: raise ValueError("paths must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0: raise ValueError("seed must be a non-negative integer")
        if not self.run_id:
            object.__setattr__(self, "run_id", uuid4().hex)
        if len(self.base_currency) != 3 or len(self.measure_currency) != 3: raise ValueError("base_currency and measure_currency must be three-letter codes")
        if self.measure not in {"LGM", "QUOTE_CURRENCY"}: raise ValueError("supported measures are LGM and QUOTE_CURRENCY")
        if self.rng.upper() not in {"PCG64", "MT19937"}: raise ValueError("supported RNGs are PCG64 and MT19937")

    def generator(self):
        """Create a fresh NumPy generator for the selected seeded bit generator."""
        bitgen = np.random.PCG64(self.seed) if self.rng.upper() == "PCG64" else np.random.MT19937(self.seed)
        return np.random.Generator(bitgen)

def build_process_time_grid(mandatory_times, steps_per_year: int = 0) -> np.ndarray:
    """Refine model times using the mandatory-boundary convention of ORE TimeGrid."""
    steps_per_year = int(steps_per_year)
    mandatory = np.asarray(tuple(float(x) for x in mandatory_times), dtype=float)
    if steps_per_year < 0: raise ValueError("steps_per_year must be non-negative")
    if mandatory.ndim != 1 or mandatory.size == 0 or not np.isfinite(mandatory).all() or np.any(mandatory < 0) or np.any(np.diff(mandatory) <= 0):
        raise ValueError("mandatory_times must be finite, non-negative, non-empty and strictly increasing")
    if mandatory[0] > 0: mandatory = np.concatenate(([0.], mandatory))
    if mandatory.size == 1: return mandatory
    n = max(int(np.floor(steps_per_year*mandatory[-1]+1)), 1)
    dt_max = mandatory[-1]/n
    result, period_begin = [0.], 0.
    for end in mandatory:
        end = float(end)
        if end <= 0: continue
        count = max(int(np.floor((end-period_begin)/dt_max+.5)), 1)
        dt = (end-period_begin)/count
        result.extend(period_begin+j*dt for j in range(1,count+1))
        period_begin=end
    return np.asarray(result)
