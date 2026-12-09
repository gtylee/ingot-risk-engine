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

import numpy as np

from ingot.exposure.array_storage import BlockFloat64Array, Float64Array, NativeStoredFloat32Array
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter
from ingot.exposure.aggregation import exposure_profile_block, native_float32_date_batch
from ingot.exposure.pfe import native_pfe_order_statistic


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


@dataclass(frozen=True)
class TradeMarkCube:
    """Raw, pre-deflation marks in ``[trade,path,date]`` order.

    Entries are base-currency amounts. Dates begin at the scenario reference
    date, and ordered path IDs must exactly match the carried identity.
    """
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    marks: Float64Array | BlockFloat64Array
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
        paths = tuple(self.path_ids)
        if not self.currency or not self.clock_id or paths != self.identity.path_ids:
            raise ValueError("currency, clock_id, and one unique path_id per path are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("mark currency/clock must match scenario identity")
        object.__setattr__(self, "currency", self.currency.upper())
        shape = (len(ids), len(paths), len(dates))
        if type(self.marks) is BlockFloat64Array:
            if self.marks.shape != shape:
                raise ValueError(f"marks must have dimensions {shape}")
        else:
            object.__setattr__(self, "marks", Float64Array.from_values(
                self.marks, shape, name="marks"))
        object.__setattr__(self, "path_ids", paths)


@dataclass(frozen=True)
class NumerairePaths:
    """Positive, dimensionless numeraires in ``[path,date]`` order.

    Each row is one path and must start at ``N(0)=1``. The date grid begins at
    the identity's clock reference date.
    """
    dates: tuple[date, ...]
    values: Float64Array
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        dates = _dates(self.dates)
        _identity_dates(dates, self.identity)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
        paths = tuple(self.path_ids)
        if not self.clock_id or paths != self.identity.path_ids:
            raise ValueError("clock_id and one unique path_id per path are required")
        if self.clock_id != self.identity.day_counter:
            raise ValueError("numeraire clock must match scenario identity")
        vals = Float64Array.from_values(self.values, (len(paths), len(dates)),
                                        name="numeraire values")
        data = vals.array
        if np.any(data <= 0.):
            raise ValueError("numeraire values must be positive")
        if not np.all(np.isclose(data[:, 0], 1., rtol=0., atol=1e-12)):
            raise ValueError("numeraire paths must be normalized to N(0)=1")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "path_ids", paths)


def numeraire_paths_from_date_path(dates: Sequence[date], values: Sequence[Sequence[float]],
                                  *, clock_id: str, identity: ScenarioIdentity) -> NumerairePaths:
    """Adapt simulator layout [date, path] to the canonical [path, date] layout."""
    try:
        rows = np.asanyarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("simulator numeraire input must have [date, path] dimensions") from exc
    if rows.shape != (len(dates), len(identity.path_ids)):
        raise ValueError("simulator numeraire input must have [date, path] dimensions")
    return NumerairePaths(tuple(dates), rows.T, clock_id, identity.path_ids, identity)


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
    values: Float64Array | BlockFloat64Array | NativeStoredFloat32Array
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
        paths = tuple(self.path_ids)
        if not self.currency or not self.clock_id or paths != self.identity.path_ids:
            raise ValueError("currency, clock_id, and one unique path_id per path are required")
        if self.currency.upper() != self.identity.base_currency or self.clock_id != self.identity.day_counter:
            raise ValueError("discounted mark currency/clock must match scenario identity")
        shape = (len(ids), len(paths), len(dates))
        if type(self.values) is BlockFloat64Array:
            if self.values.shape != shape:
                raise ValueError(f"discounted marks must have dimensions {shape}")
        else:
            owner = NativeStoredFloat32Array if isinstance(self.values, NativeStoredFloat32Array) else Float64Array
            object.__setattr__(self, "values", owner.from_values(
                self.values, shape, name="discounted marks"))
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
    if not isinstance(cube, TradeMarkCube) or not isinstance(numeraires, NumerairePaths):
        raise TypeError("deflation requires raw TradeMarkCube and NumerairePaths")
    if cube.dates != numeraires.dates or cube.clock_id != numeraires.clock_id:
        raise ValueError("mark and numeraire date/clock grids must match")
    if cube.identity != numeraires.identity:
        raise ValueError("mark and numeraire path identities must match in order")
    if cube.currency.upper() != numeraires.identity.measure_currency:
        raise ValueError("mark currency must match scenario measure currency")
    # Each mark is divided once in float64 on aligned axes. The immutable
    # output constructor rejects overflow/nonfinite results, as before.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if type(cube.marks) is BlockFloat64Array:
            numeraire = numeraires.values.array
            if cube.marks.transpose_rows:
                numeraire = numeraire.T
            rows = tuple(Float64Array.from_values(np.divide(row.array, numeraire),
                         row.shape, name="deflated trade row") for row in cube.marks.rows)
            values = BlockFloat64Array.from_rows(rows, transpose_rows=cube.marks.transpose_rows)
        else:
            values = np.divide(cube.marks.array, numeraires.values.array[None, :, :])
    return DiscountedMarkCube(cube.trade_ids, cube.dates, values,
        cube.currency, cube.clock_id, cube.path_ids, cube.identity)


def _aggregate_profile_values(
    cube: TradeMarkCube | DiscountedMarkCube,
    assignments: NettingAssignments,
    *,
    quantile: float,
    profile_type: type[ExposureProfiles] | type[DeflatedExposureProfiles],
    netting_sets: tuple[str, ...] | None = None,
) -> dict[str, ExposureProfiles | DeflatedExposureProfiles]:
    if cube.trade_ids != assignments.trade_ids:
        raise ValueError("assignment trade_ids must exactly match cube trade_ids and order")
    if not math.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must lie in [0, 1]")
    values = (cube.values if isinstance(cube, DiscountedMarkCube) else cube.marks).array
    npaths, ndates = values.shape[1:]
    # Work in small date blocks: vectorized clipping/order statistics need
    # only one netting set's current [path,date] marks, never a second cube.
    result = {}
    ordered = tuple(dict.fromkeys(assignments.netting_sets))
    if netting_sets is not None:
        if len(set(netting_sets)) != len(netting_sets) or not set(netting_sets) <= set(ordered):
            raise ValueError("selected nets must uniquely belong to the cube assignments")
        ordered = tuple(ns for ns in ordered if ns in netting_sets)
    for ns in ordered:
        inds = [i for i, value in enumerate(assignments.netting_sets) if value == ns]
        date_batch = native_float32_date_batch(len(inds), npaths) if values.dtype == np.float32 else 16
        epe, ene, pfe = (np.empty(ndates, dtype=float) for _ in range(3))
        for start in range(0, ndates, date_batch):
            stop = min(ndates, start + date_batch)
            if values.dtype == np.float32:
                block = (values[inds[0]:inds[0]+1, :, start:stop] if len(inds) == 1
                         else values[inds, :, start:stop])
                epe[start:stop], ene[start:stop], pfe[start:stop] = exposure_profile_block(block, quantile)
                del block  # avoid retaining one block while allocating the next
                continue
            # Arbitrary double marks retain the original per-date ordered
            # reduction, without allocating a block of copied trade marks.
            if len(inds) == 1:
                net = values[inds[0], :, start:stop]
            else:
                net = np.empty((npaths, stop - start), dtype=float)
                for offset, d in enumerate(range(start, stop)):
                    rows = values[inds, :, d].tolist()
                    net[:, offset] = [sum(path) for path in zip(*rows, strict=True)]
            epe[start:stop] = [sum(row) / npaths for row in np.maximum(net, 0.).T.tolist()]
            ene[start:stop] = [sum(row) / npaths for row in np.maximum(-net, 0.).T.tolist()]
            pfe[start:stop] = native_pfe_order_statistic(net, quantile, path_axis=0)
        result[ns] = profile_type(cube.dates, tuple(epe), tuple(ene), tuple(pfe),
                                  cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    return result


def aggregate_exposures(cube: DiscountedMarkCube, assignments: NettingAssignments,
                        *, quantile: float = 0.95,
                        netting_sets: tuple[str, ...] | None = None) -> dict[str, DeflatedExposureProfiles]:
    """Aggregate explicitly deflated marks, optionally selecting legal nets."""
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("deflated exposure aggregation requires DiscountedMarkCube")
    return _aggregate_profile_values(
        cube, assignments, quantile=quantile, profile_type=DeflatedExposureProfiles, netting_sets=netting_sets)


def aggregate_raw_exposures(cube: TradeMarkCube, assignments: NettingAssignments,
                            *, quantile: float = 0.95,
                            netting_sets: tuple[str, ...] | None = None) -> dict[str, ExposureProfiles]:
    """Aggregate raw marks for ORE-style reported EPE, ENE and PFE.

    Values are netted within each path before positive/negative parts and the
    non-negative order statistic at ``floor(q*(n-1)+0.5)`` are calculated.
    No numeraire is applied by this operation. Optional netting_sets selects
    whole legal nets; every constituent row retains the original order.
    """
    if not isinstance(cube, TradeMarkCube):
        raise TypeError("raw exposure aggregation requires TradeMarkCube")
    return _aggregate_profile_values(
        cube, assignments, quantile=quantile, profile_type=ExposureProfiles, netting_sets=netting_sets)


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
    cva, dva = cva_dva_endpoint_values(profiles.epe, profiles.ene, credit)
    return XvaResult(cva, dva)


def cva_dva_endpoint_range(epe, ene, credit: CreditInputs, *, date_start: int):
    """Contiguous endpoint contributions on the original global credit grid.

    The first local date is credit-bearing unless it is the global as-of.
    No additional discount is applied to already-deflated exposures.
    """
    if (type(date_start) is not int or date_start < 0 or len(epe) != len(ene)
            or not len(epe) or date_start + len(epe) > len(credit.dates)):
        raise ValueError("exposure slice must align to the original credit dates")
    cva = dva = 0.0
    for local in range(1 if date_start == 0 else 0, len(epe)):
        i = date_start + local
        cva = cva + (1 - credit.counterparty_recovery) * epe[local] * (credit.counterparty_survival[i-1] - credit.counterparty_survival[i])
        dva = dva + (1 - credit.own_recovery) * ene[local] * (credit.own_survival[i-1] - credit.own_survival[i])
    return cva, dva


def cva_dva_endpoint_values(epe, ene, credit: CreditInputs):
    """Shared full-grid endpoint arithmetic for already-deflated profiles."""
    if len(epe) != len(credit.dates) or len(ene) != len(credit.dates):
        raise ValueError("full exposure profile must match credit dates")
    return cva_dva_endpoint_range(epe, ene, credit, date_start=0)
