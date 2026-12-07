"""Pure exposure kernels over explicitly labelled path cubes.

Raw marks use ``[trade,path,date]`` in base-currency units, while numeraires
use ``[path,date]`` after the explicit adapter. The collateral package consumes
raw marks and has a separate closeout result; it does not bridge those results
to the numeraire-deflated CVA/DVA profiles in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter


def _dates(values: Sequence[date]) -> tuple[date, ...]:
    result = tuple(values)
    if not result or any(not isinstance(d, date) for d in result):
        raise ValueError("dates must contain at least one date value")
    if any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError("dates must be strictly increasing")
    return result


def _identity_dates(values: tuple[date, ...], identity: ScenarioIdentity) -> None:
    if values[0] != identity.clock_reference_date:
        raise ValueError("profile date grid must start at the scenario clock reference date")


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
    """Raw, pre-deflation marks in ``[trade,path,date]`` order.

    Entries are base-currency amounts. Dates begin at the scenario reference
    date, and ordered path IDs must exactly match the carried identity.
    """
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    marks: tuple[tuple[tuple[float, ...], ...], ...]
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        ids, dates = tuple(self.trade_ids), _dates(self.dates)
        _identity_dates(dates, self.identity)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        if not ids or any(not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("trade_ids must be non-empty and unique")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        values = _cube(self.marks, len(ids), len(dates), "marks")
        paths = tuple(self.path_ids)
        if not self.currency or not self.clock_id or len(paths) != len(values[0]) or paths != self.identity.path_ids:
            raise ValueError("currency, clock_id, and one unique path_id per path are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("mark currency/clock must match scenario identity")
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "marks", values)
        object.__setattr__(self, "path_ids", paths)


@dataclass(frozen=True)
class NumerairePaths:
    """Positive, dimensionless numeraires in ``[path,date]`` order.

    Each row is one path and must start at ``N(0)=1``. The date grid begins at
    the identity's clock reference date.
    """
    dates: tuple[date, ...]
    values: tuple[tuple[float, ...], ...]
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        dates = _dates(self.dates)
        _identity_dates(dates, self.identity)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        vals = _matrix(self.values, len(dates), "numeraire values")
        if any(v <= 0 for row in vals for v in row):
            raise ValueError("numeraire values must be positive")
        paths = tuple(self.path_ids)
        if not self.clock_id or len(paths) != len(vals) or paths != self.identity.path_ids:
            raise ValueError("clock_id and one unique path_id per path are required")
        if self.clock_id != self.identity.day_counter:
            raise ValueError("numeraire clock must match scenario identity")
        if any(not math.isclose(row[0], 1.0, rel_tol=0.0, abs_tol=1e-12) for row in vals):
            raise ValueError("numeraire paths must be normalized to N(0)=1")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "path_ids", paths)


def numeraire_paths_from_date_path(dates: Sequence[date], values: Sequence[Sequence[float]],
                                  *, clock_id: str, identity: ScenarioIdentity) -> NumerairePaths:
    """Adapt simulator layout [date, path] to the canonical [path, date] layout."""
    rows = tuple(tuple(row) for row in values)
    if len(rows) != len(dates) or not rows or any(len(row) != len(identity.path_ids) for row in rows):
        raise ValueError("simulator numeraire input must have [date, path] dimensions")
    return NumerairePaths(tuple(dates), tuple(zip(*rows)), clock_id, identity.path_ids, identity)


def numeraire_paths_from_scenario(paths, currency: str) -> NumerairePaths:
    """Adapt actual ``ScenarioPaths`` numeraires from ``[date,path]`` to ``[path,date]``."""
    if currency.upper() != paths.identity.measure_currency:
        raise ValueError("requested numeraire currency must match scenario measure currency")
    return numeraire_paths_from_date_path(paths.grid.calendar_dates, paths.numeraires[currency.upper()],
                                          clock_id=paths.grid.model_clock, identity=paths.identity)


@dataclass(frozen=True)
class DiscountedMarkCube:
    """Marks divided by the selected numeraire once, in ``[trade,path,date]``.

    Its values remain labelled in base-currency mark units; this type records
    that numeraire deflation has already been applied.
    """
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    values: tuple[tuple[tuple[float, ...], ...], ...]
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        ids, dates = tuple(self.trade_ids), _dates(self.dates)
        _identity_dates(dates, self.identity)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        if not ids or any(not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("trade_ids must be non-empty and unique")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        values = _cube(self.values, len(ids), len(dates), "discounted marks")
        paths = tuple(self.path_ids)
        if not self.currency or not self.clock_id or len(paths) != len(values[0]) or paths != self.identity.path_ids:
            raise ValueError("currency, clock_id, and one unique path_id per path are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("discounted mark currency/clock must match scenario identity")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "path_ids", paths)


@dataclass(frozen=True)
class NettingAssignments:
    """Map each trade ID, in exact cube order, to one netting-set label."""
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
    """Raw currency-unit EPE/ENE/PFE without numeraire deflation."""
    dates: tuple[date, ...]
    epe: tuple[float, ...]
    ene: tuple[float, ...]
    pfe: tuple[float, ...]
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        dates = _dates(self.dates)
        _identity_dates(dates, self.identity)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        object.__setattr__(self, "dates", dates)
        paths = tuple(self.path_ids)
        if not self.currency or not self.clock_id or paths != self.identity.path_ids:
            raise ValueError("currency, clock_id, and unique path_ids are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("exposure profile currency/clock must match scenario identity")
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())
        for key in ("epe", "ene", "pfe"):
            vals = tuple(float(x) for x in getattr(self, key))
            if len(vals) != len(dates) or any(not math.isfinite(x) or x < 0 for x in vals):
                raise ValueError(f"{key} must match dates and be finite and non-negative")
            object.__setattr__(self, key, vals)


@dataclass(frozen=True)
class DeflatedExposureProfiles:
    """Profile from marks divided once by a dimensionless selected numeraire.

    The direct CVA/DVA kernel consumes this type and does not add a second
    discount factor.
    """
    dates: tuple[date, ...]
    epe: tuple[float, ...]
    ene: tuple[float, ...]
    pfe: tuple[float, ...]
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        raw = ExposureProfiles(self.dates, self.epe, self.ene, self.pfe,
                               self.currency, self.clock_id, self.path_ids, self.identity)
        for key in ("dates", "epe", "ene", "pfe", "path_ids", "clock_id"):
            object.__setattr__(self, key, getattr(raw, key))
        if not self.currency or not self.clock_id:
            raise ValueError("currency and clock_id are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("deflated profile currency/clock must match scenario identity")
        object.__setattr__(self, "currency", self.currency.upper())


@dataclass(frozen=True)
class CreditInputs:
    """Caller-supplied counterparty/own survival probabilities and recoveries."""
    dates: tuple[date, ...]
    counterparty_survival: tuple[float, ...]
    own_survival: tuple[float, ...]
    counterparty_recovery: float
    own_recovery: float
    clock_id: str
    provenance: str

    def __post_init__(self):
        dates = _dates(self.dates)
        if not self.clock_id:
            raise ValueError("clock_id is required")
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("credit curve provenance must be non-empty")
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
    """Divide each raw mark by its matching path/date numeraire exactly once.

    Full identity, ordered paths, date grid, clock and measure currency must
    agree. Collateral calculations use the raw input type instead.
    """
    if cube.dates != numeraires.dates or cube.clock_id != numeraires.clock_id:
        raise ValueError("mark and numeraire date/clock grids must match")
    if cube.identity != numeraires.identity:
        raise ValueError("mark and numeraire path identities must match in order")
    if cube.currency.upper() != numeraires.identity.measure_currency:
        raise ValueError("mark currency must match scenario measure currency")
    return DiscountedMarkCube(cube.trade_ids, cube.dates, tuple(
        tuple(tuple(v / numeraires.values[p][d] for d, v in enumerate(path))
              for p, path in enumerate(trade)) for trade in cube.marks),
        cube.currency, cube.clock_id, cube.path_ids, cube.identity)


def _aggregate_profile_values(
    cube: TradeMarkCube | DiscountedMarkCube,
    assignments: NettingAssignments,
    *,
    quantile: float,
    profile_type: type[ExposureProfiles] | type[DeflatedExposureProfiles],
) -> dict[str, ExposureProfiles | DeflatedExposureProfiles]:
    if cube.trade_ids != assignments.trade_ids:
        raise ValueError("assignment trade_ids must exactly match cube trade_ids and order")
    if not math.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0, 1]")
    values = cube.values if isinstance(cube, DiscountedMarkCube) else cube.marks
    npaths, ndates = len(values[0]), len(cube.dates)
    result = {}
    for ns in dict.fromkeys(assignments.netting_sets):
        inds = [i for i, value in enumerate(assignments.netting_sets) if value == ns]
        epe, ene, pfe = [], [], []
        for d in range(ndates):
            marks = [sum(values[i][p][d] for i in inds) for p in range(npaths)]
            epe.append(sum(max(v, 0.0) for v in marks) / npaths)
            ene.append(sum(max(-v, 0.0) for v in marks) / npaths)
            idx = int(math.floor(quantile * (npaths - 1) + 0.5))
            pfe.append(max(sorted(marks)[idx], 0.0))
        result[ns] = profile_type(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
                                  cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return result


def aggregate_exposures(cube: DiscountedMarkCube, assignments: NettingAssignments,
                        *, quantile: float = 0.95) -> dict[str, DeflatedExposureProfiles]:
    """Aggregate explicitly deflated marks for direct CVA/DVA kernels."""
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("deflated exposure aggregation requires DiscountedMarkCube")
    return _aggregate_profile_values(
        cube, assignments, quantile=quantile, profile_type=DeflatedExposureProfiles)


def aggregate_raw_exposures(cube: TradeMarkCube, assignments: NettingAssignments,
                            *, quantile: float = 0.95) -> dict[str, ExposureProfiles]:
    """Aggregate raw marks for ORE-style reported EPE, ENE and PFE.

    Values are netted within each path before positive/negative parts and the
    non-negative order statistic at ``floor(q*(n-1)+0.5)`` are calculated.
    No numeraire is applied by this operation.
    """
    if not isinstance(cube, TradeMarkCube):
        raise TypeError("raw exposure aggregation requires TradeMarkCube")
    return _aggregate_profile_values(
        cube, assignments, quantile=quantile, profile_type=ExposureProfiles)


def compute_cva_dva(profiles: DeflatedExposureProfiles, credit: CreditInputs) -> XvaResult:
    """Integrate deflated exposure endpoints against survival decrements.

    For each ``(t[i-1], t[i]]``, apply loss-given-default to EPE/ENE at ``t[i]``
    times the corresponding survival decrement. No extra discount factor is
    applied. Collateral closeout outputs are raw and have no bridge into this
    function yet.
    """
    if not isinstance(profiles, DeflatedExposureProfiles):
        raise TypeError("CVA/DVA requires numeraire-deflated exposure profiles")
    if profiles.dates != credit.dates or profiles.clock_id != credit.clock_id:
        raise ValueError("exposure and credit date/clock grids must match")
    cva = dva = 0.0
    for i in range(1, len(profiles.dates)):
        cva += (1 - credit.counterparty_recovery) * profiles.epe[i] * (credit.counterparty_survival[i-1] - credit.counterparty_survival[i])
        dva += (1 - credit.own_recovery) * profiles.ene[i] * (credit.own_survival[i-1] - credit.own_survival[i])
    return XvaResult(cva, dva)
