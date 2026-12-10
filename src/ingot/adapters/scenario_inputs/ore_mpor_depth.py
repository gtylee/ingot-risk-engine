"""Typed pairing and one-time deflation for explicit ORE closeout cube depth."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NumerairePaths
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True)
class MporCloseoutDepthSlice:
    """Raw closeout-depth values indexed by their paired default-date row."""

    trade_ids: tuple[str, ...]
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    values: np.ndarray
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity
    depth_index: int
    stored_precision_bits: int = 32
    exercise_trade_ids: tuple[str, ...] = ()
    exercise_state_sha256: str | None = None

    def __post_init__(self):
        ids, defaults, closeouts, paths = (tuple(self.trade_ids), tuple(self.default_dates),
            tuple(self.closeout_dates), tuple(self.path_ids))
        exercise_ids = tuple(self.exercise_trade_ids)
        values = np.asarray(self.values, dtype=np.float32).astype(float, copy=True)
        if (not ids or len(set(ids)) != len(ids) or not paths or paths != self.identity.path_ids
                or not isinstance(self.identity, ScenarioIdentity)
                or not defaults or len(defaults) != len(closeouts)
                or any(type(day) is not date for day in (*defaults, *closeouts))
                or any(a >= b for a, b in zip(defaults, defaults[1:]))
                or any(default >= closeout for default, closeout in zip(defaults, closeouts))
                or values.shape != (len(ids), len(paths), len(defaults))
                or not np.isfinite(values).all() or type(self.depth_index) is not int
                or self.depth_index != 1 or self.stored_precision_bits != 32
                or len(set(exercise_ids)) != len(exercise_ids)
                or not set(exercise_ids) <= set(ids)
                or (bool(exercise_ids) != (self.exercise_state_sha256 is not None))
                or (self.exercise_state_sha256 is not None
                    and (len(self.exercise_state_sha256) != 64
                         or any(ch not in "0123456789abcdef" for ch in self.exercise_state_sha256)))
                or self.currency.upper() != self.identity.base_currency
                or self.clock_id != self.identity.day_counter):
            raise ValueError("invalid explicit closeout depth slice axes, units, or provenance")
        values.setflags(write=False)
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closeouts)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "exercise_trade_ids", exercise_ids)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class MporDeflatedCloseoutSlice:
    """Closeout values deflated at each paired default date."""

    source: MporCloseoutDepthSlice
    values: np.ndarray

    def __post_init__(self):
        values = np.array(self.values, dtype=float, copy=True)
        if (not isinstance(self.source, MporCloseoutDepthSlice)
                or values.shape != self.source.values.shape or not np.isfinite(values).all()):
            raise ValueError("deflated closeout values must match the explicit source depth slice")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class MporDefaultCloseoutPair:
    """Default marks plus explicitly paired ORE closeout-depth values.

    ORE's closeout accessor deflates depth-one values by the default-date
    numeraire. The paired raw slice stays separate until that one conversion.
    """

    default_marks: DiscountedMarkCube
    closeout_depth: MporCloseoutDepthSlice
    default_depth_index: int = 0
    mpor_mode: str = "StickyDate"
    cashflow_mode: str = "NonePay"
    calculation_type: str = "NoLag"
    model_fingerprint: str = ""
    source_sha256: tuple[tuple[str, str], ...] = ()
    payment_ledger_sha256: str | None = None

    def __post_init__(self):
        closeout = self.closeout_depth
        hashes = tuple(sorted(self.source_sha256))
        if (not isinstance(self.default_marks, DiscountedMarkCube)
                or not isinstance(closeout, MporCloseoutDepthSlice)
                or closeout.trade_ids != self.default_marks.trade_ids
                or closeout.identity != self.default_marks.identity
                or closeout.currency != self.default_marks.currency
                or closeout.clock_id != self.default_marks.clock_id
                or closeout.path_ids != self.default_marks.path_ids
                or closeout.default_dates != self.default_marks.dates[1:]
                or type(self.default_depth_index) is not int or self.default_depth_index != 0
                or closeout.depth_index != 1
                or self.mpor_mode != "StickyDate" or self.cashflow_mode != "NonePay"
                or self.calculation_type != "NoLag"
                or len(self.model_fingerprint) != 64
                or any(ch not in "0123456789abcdef" for ch in self.model_fingerprint)
                or not {key for key, _ in hashes} >= {"simulation", "csa"}
                or len({key for key, _ in hashes}) != len(hashes)
                or any(len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
                       for _, value in hashes)
                or (self.payment_ledger_sha256 is not None
                    and (len(self.payment_ledger_sha256) != 64
                         or any(ch not in "0123456789abcdef" for ch in self.payment_ledger_sha256)))):
            raise ValueError("MPOR pair must bind matching default/closeout depth and supported source controls")
        object.__setattr__(self, "source_sha256", hashes)

    def closeout_deflated_at_default(self, numeraires: NumerairePaths) -> MporDeflatedCloseoutSlice:
        """Convert raw closeout marks using the paired default-date numeraire once."""
        if (not isinstance(numeraires, NumerairePaths)
                or numeraires.identity != self.default_marks.identity
                or numeraires.path_ids != self.default_marks.path_ids
                or numeraires.dates != self.default_marks.dates):
            raise ValueError("default-date numeraires must match the paired source scenario identity")
        rows = tuple(self.default_marks.dates.index(day) for day in self.closeout_depth.default_dates)
        denominator = np.asarray(numeraires.values.array, dtype=float)[:, rows]
        values = self.closeout_depth.values / denominator[None, :, :]
        return MporDeflatedCloseoutSlice(self.closeout_depth, values)
