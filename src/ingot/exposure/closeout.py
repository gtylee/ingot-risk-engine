"""Closeout-date numeraire deflation without a second discounting step."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.scenario_identity import ScenarioIdentity
from .kernels import NumerairePaths


def _ordered_dates(values, name):
    result = tuple(values)
    if not result or any(type(d) is not date for d in result):
        raise ValueError(f"{name} must contain date values")
    if any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return result


@dataclass(frozen=True)
class DefaultProbabilityIncrements:
    """Default probability mass indexed by exact default date t."""
    dates: tuple[date, ...]
    increments: tuple[float, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("default probability increments require ScenarioIdentity")
        dates = _ordered_dates(self.dates, "default probability dates")
        values = tuple(float(x) for x in self.increments)
        if len(values) != len(dates) or any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
            raise ValueError("default probability increments must be finite values in [0, 1]")
        if sum(values) > 1.0 + 1e-12:
            raise ValueError("default probability increments cannot sum above one")
        if dates[0] < self.identity.clock_reference_date:
            raise ValueError("default probability dates precede scenario reference date")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "increments", values)


@dataclass(frozen=True)
class DeflatedCloseoutPaths:
    """Raw closeout paths divided by N(tau), retaining PD increments at t."""
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    deflation_dates: tuple[date, ...]
    values: tuple[tuple[float, ...], ...]  # [default event, path], per numeraire at closeout
    currency: str
    netting_set: str
    identity: ScenarioIdentity
    default_probabilities: DefaultProbabilityIncrements
    deflation_convention: str = "numeraire_at_closeout"

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("deflated closeout paths require ScenarioIdentity")
        if not isinstance(self.default_probabilities, DefaultProbabilityIncrements):
            raise TypeError("typed DefaultProbabilityIncrements are required")
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        deflation_dates = _ordered_dates(self.deflation_dates, "deflation_dates")
        values = tuple(tuple(float(x) for x in row) for row in self.values)
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("default and closeout date axes must match")
        if deflation_dates != closes:
            raise ValueError("closeout paths must be deflated on the closeout date axis tau")
        if len(values) != len(defaults) or not values or not values[0] or any(len(row) != len(values[0]) for row in values):
            raise ValueError("deflated closeout values must have [default event, path] dimensions")
        if any(not math.isfinite(x) for row in values for x in row):
            raise ValueError("deflated closeout values must be finite")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        if (len(code) != 3 or not code.isascii() or not code.isalpha()
                or code != self.identity.base_currency or code != self.identity.measure_currency):
            raise ValueError("deflated closeout currency must match scenario base and measure currencies")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("deflated closeout netting_set is required")
        if len(values[0]) != len(self.identity.path_ids) or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("deflated closeout axes must match scenario identity")
        if self.default_probabilities.identity != self.identity or self.default_probabilities.dates != defaults:
            raise ValueError("default probability increments must match identity and default date axis t")
        if self.deflation_convention != "numeraire_at_closeout":
            raise ValueError("deflation convention must be numeraire_at_closeout")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "deflation_dates", deflation_dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "currency", code)


def deflate_closeout_paths(
    raw: CollateralizedCloseoutPaths,
    numeraires: NumerairePaths,
    default_probabilities: DefaultProbabilityIncrements,
) -> DeflatedCloseoutPaths:
    """Deflate raw closeout values by each path's exact N(tau), retaining dPD(t).

    No discount curve is accepted or applied. This output is already in
    numeraire-deflated units and must not be discounted a second time.
    """
    if not isinstance(raw, CollateralizedCloseoutPaths):
        raise TypeError("raw CollateralizedCloseoutPaths are required")
    if not isinstance(numeraires, NumerairePaths):
        raise TypeError("typed NumerairePaths are required")
    if not isinstance(default_probabilities, DefaultProbabilityIncrements):
        raise TypeError("typed DefaultProbabilityIncrements are required")
    if raw.identity != numeraires.identity or raw.identity != default_probabilities.identity:
        raise ValueError("closeout, numeraire and default probability scenario identities must match")
    if numeraires.dates[0] != raw.identity.clock_reference_date:
        raise ValueError("numeraire grid must start at the scenario clock reference date")
    if default_probabilities.dates != raw.default_dates:
        raise ValueError("default probability increments must be indexed by exact default dates t")
    if len(raw.raw_exposure[0]) != len(numeraires.path_ids) or numeraires.path_ids != raw.identity.path_ids:
        raise ValueError("closeout and numeraire path ordering must match scenario identity")
    index = {day: i for i, day in enumerate(numeraires.dates)}
    if any(day not in index for day in raw.closeout_dates):
        raise ValueError("every closeout date tau must exist on the exact numeraire grid")
    values = tuple(tuple(raw.raw_exposure[event][path] / numeraires.values[path][index[closeout]]
                         for path in range(len(numeraires.path_ids)))
                   for event, closeout in enumerate(raw.closeout_dates))
    return DeflatedCloseoutPaths(
        default_dates=raw.default_dates,
        closeout_dates=raw.closeout_dates,
        deflation_dates=raw.closeout_dates,
        values=values,
        currency=raw.currency,
        netting_set=raw.netting_set,
        identity=raw.identity,
        default_probabilities=default_probabilities,
    )
