"""Pure exposure kernels over immutable synthetic path cubes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence


def _dates(values: Sequence[date]) -> tuple[date, ...]:
    result = tuple(values)
    if not result or any(not isinstance(d, date) for d in result):
        raise ValueError("dates must contain at least one date value")
    if any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError("dates must be strictly increasing")
    return result


def _matrix(values: Sequence[Sequence[float]], cols: int, name: str) -> tuple[tuple[float, ...], ...]:
    result = tuple(tuple(float(v) for v in row) for row in values)
    if not result or any(len(row) != cols for row in result):
        raise ValueError(f"{name} must be a non-empty rectangular matrix with {cols} columns")
    if any(not math.isfinite(v) for row in result for v in row):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _cube(values: Sequence[Sequence[Sequence[float]]], ntrades: int, ndates: int, name: str):
    result = tuple(_matrix(trade, ndates, name) for trade in values)
    if len(result) != ntrades or not result or any(len(trade) != len(result[0]) for trade in result):
        raise ValueError(f"{name} must have matching trade and path dimensions")
    return result


@dataclass(frozen=True)
class TradeMarkCube:
    """Raw base-currency marks indexed [trade, path, date]."""
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    marks: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self):
        ids, dates = tuple(self.trade_ids), _dates(self.dates)
        if not ids or any(not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("trade_ids must be non-empty and unique")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "marks", _cube(self.marks, len(ids), len(dates), "marks"))


@dataclass(frozen=True)
class NumerairePaths:
    """Positive simulation numeraires indexed [path, date]."""
    dates: tuple[date, ...]
    values: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        dates = _dates(self.dates)
        vals = _matrix(self.values, len(dates), "numeraire values")
        if any(v <= 0 for row in vals for v in row):
            raise ValueError("numeraire values must be positive")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", vals)


@dataclass(frozen=True)
class DiscountedMarkCube:
    """Marks divided by numeraire once, indexed [trade, path, date]."""
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    values: tuple[tuple[tuple[float, ...], ...], ...]

    def __post_init__(self):
        ids, dates = tuple(self.trade_ids), _dates(self.dates)
        if not ids or any(not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("trade_ids must be non-empty and unique")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", _cube(self.values, len(ids), len(dates), "discounted marks"))


@dataclass(frozen=True)
class NettingAssignments:
    trade_ids: tuple[str, ...]
    netting_sets: tuple[str, ...]

    def __post_init__(self):
        ids, sets = tuple(self.trade_ids), tuple(self.netting_sets)
        if not ids or len(ids) != len(sets) or len(set(ids)) != len(ids) or any(not x for x in sets):
            raise ValueError("netting assignments need one non-empty set per unique trade")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "netting_sets", sets)


@dataclass(frozen=True)
class ExposureProfiles:
    dates: tuple[date, ...]
    epe: tuple[float, ...]
    ene: tuple[float, ...]
    pfe: tuple[float, ...]

    def __post_init__(self):
        dates = _dates(self.dates)
        object.__setattr__(self, "dates", dates)
        for key in ("epe", "ene", "pfe"):
            vals = tuple(float(x) for x in getattr(self, key))
            if len(vals) != len(dates) or any(not math.isfinite(x) or x < 0 for x in vals):
                raise ValueError(f"{key} must match dates and be finite and non-negative")
            object.__setattr__(self, key, vals)


@dataclass(frozen=True)
class CreditInputs:
    """Counterparty/own survival curves and recoveries sampled at profile dates."""
    dates: tuple[date, ...]
    counterparty_survival: tuple[float, ...]
    own_survival: tuple[float, ...]
    counterparty_recovery: float
    own_recovery: float

    def __post_init__(self):
        dates = _dates(self.dates)
        object.__setattr__(self, "dates", dates)
        for key in ("counterparty_survival", "own_survival"):
            vals = tuple(float(x) for x in getattr(self, key))
            if len(vals) != len(dates) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in vals):
                raise ValueError(f"{key} must match dates and lie in [0, 1]")
            if any(a < b for a, b in zip(vals, vals[1:])):
                raise ValueError(f"{key} must be non-increasing")
            object.__setattr__(self, key, vals)
        for key in ("counterparty_recovery", "own_recovery"):
            val = float(getattr(self, key))
            if not math.isfinite(val) or not 0 <= val <= 1:
                raise ValueError(f"{key} must lie in [0, 1]")
            object.__setattr__(self, key, val)


@dataclass(frozen=True)
class XvaResult:
    cva: float
    dva: float


def deflate_marks(cube: TradeMarkCube, numeraires: NumerairePaths) -> DiscountedMarkCube:
    """Divide raw marks by the matching path numeraire exactly once."""
    if cube.dates != numeraires.dates:
        raise ValueError("mark and numeraire dates must match")
    if len(cube.marks[0]) != len(numeraires.values):
        raise ValueError("numeraire and mark path counts must match")
    return DiscountedMarkCube(cube.trade_ids, cube.dates, tuple(
        tuple(tuple(v / numeraires.values[p][d] for d, v in enumerate(path))
              for p, path in enumerate(trade)) for trade in cube.marks))


def aggregate_exposures(cube: DiscountedMarkCube, assignments: NettingAssignments,
                        *, quantile: float = 0.95) -> dict[str, ExposureProfiles]:
    """Net marks by set/path before expectation. PFE uses rounded order-statistic index.

    PFE at the first date is calculated from the supplied first-date marks using
    the same quantile convention; no future closeout mark is substituted.
    """
    if cube.trade_ids != assignments.trade_ids:
        raise ValueError("assignment trade_ids must exactly match cube trade_ids and order")
    if not math.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0, 1]")
    npaths, ndates = len(cube.values[0]), len(cube.dates)
    result = {}
    for ns in dict.fromkeys(assignments.netting_sets):
        inds = [i for i, value in enumerate(assignments.netting_sets) if value == ns]
        epe, ene, pfe = [], [], []
        for d in range(ndates):
            marks = [sum(cube.values[i][p][d] for i in inds) for p in range(npaths)]
            epe.append(sum(max(v, 0.0) for v in marks) / npaths)
            ene.append(sum(max(-v, 0.0) for v in marks) / npaths)
            idx = int(math.floor(quantile * (npaths - 1) + 0.5))
            pfe.append(max(sorted(marks)[idx], 0.0))
        result[ns] = ExposureProfiles(cube.dates, tuple(epe), tuple(ene), tuple(pfe))
    return result


def compute_cva_dva(profiles: ExposureProfiles, credit: CreditInputs,
                    discount_factors: Sequence[float]) -> XvaResult:
    """Right-endpoint integration: right-date exposure/discount times interval Δsurvival."""
    if profiles.dates != credit.dates:
        raise ValueError("exposure and credit dates must match")
    dfs = tuple(float(x) for x in discount_factors)
    if len(dfs) != len(profiles.dates) or any(not math.isfinite(x) or x < 0 for x in dfs):
        raise ValueError("discount factors must match dates and be finite and non-negative")
    cva = dva = 0.0
    for i in range(1, len(profiles.dates)):
        cva += (1 - credit.counterparty_recovery) * dfs[i] * profiles.epe[i] * (credit.counterparty_survival[i-1] - credit.counterparty_survival[i])
        dva += (1 - credit.own_recovery) * dfs[i] * profiles.ene[i] * (credit.own_survival[i-1] - credit.own_survival[i])
    return XvaResult(cva, dva)
