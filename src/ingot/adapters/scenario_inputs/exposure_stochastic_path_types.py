"""Source provenance and exposure-cube outputs for supplied raw Exposure paths."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.exposure import TradeMarkCube
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths


@dataclass(frozen=True, slots=True)
class ExposureStochasticPathValues:
    """EUR marks and paid event amounts for every source trade, [date,path]."""

    dates: tuple
    identity: ScenarioIdentity
    marks_eur: Mapping[str, np.ndarray]
    paid_eur: Mapping[str, np.ndarray]
    settled_trade_ids: tuple[str, ...]
    expired_trade_ids: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    model_spec_fingerprint: str
    model_fingerprints: tuple[str, str]
    curve_fingerprints: tuple[str, str]
    path_arrays_fingerprint: str
    scope: str = "original Exposure product path valuation; source model calibration and ORE XVA remain external"

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        marks, paid = {}, {}
        for name, target in (("marks_eur", marks), ("paid_eur", paid)):
            for trade_id, array in getattr(self, name).items():
                value = np.array(array, dtype=float, copy=True)
                if not trade_id or value.shape != (len(dates), len(self.identity.path_ids)) or not np.isfinite(value).all():
                    raise ValueError(f"{name}[{trade_id}] must be finite [date,path] values")
                value.setflags(write=False)
                target[trade_id] = value
        settled, expired = tuple(self.settled_trade_ids), tuple(self.expired_trade_ids)
        if (not dates or dates[0] != self.identity.clock_reference_date
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or self.identity.measure != DOMESTIC_BANK_ACCOUNT
                or self.identity.base_currency != "EUR" or self.identity.measure_currency != "EUR"
                or not marks or marks.keys() != paid.keys()
                or len(set(marks)) != len(marks)
                or set(settled) & set(expired) or not set(settled + expired).issubset(marks)):
            raise ValueError("Exposure path values require aligned EUR trades and domestic path identity")
        sources = tuple((str(name), str(digest)) for name, digest in self.source_sha256)
        if (not sources or len({name for name, _ in sources}) != len(sources)
                or any(len(digest) != 64 for _, digest in sources)
                or not self.model_spec_fingerprint or len(self.path_arrays_fingerprint) != 64
                or len(self.model_fingerprints) != 2 or len(self.curve_fingerprints) != 2):
            raise ValueError("Exposure path provenance must include complete source and model fingerprints")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "marks_eur", MappingProxyType(marks))
        object.__setattr__(self, "paid_eur", MappingProxyType(paid))
        object.__setattr__(self, "settled_trade_ids", settled)
        object.__setattr__(self, "expired_trade_ids", expired)
        object.__setattr__(self, "source_sha256", sources)

    @property
    def trade_ids(self) -> tuple[str, ...]:
        return tuple(self.marks_eur)

    def trade_mark_cube(self) -> TradeMarkCube:
        """Return the source-ordered marks in canonical trade/path/date order."""
        return TradeMarkCube(self.trade_ids, self.dates,
            tuple(tuple(map(tuple, self.marks_eur[trade].T)) for trade in self.trade_ids),
            "EUR", self.identity.day_counter, self.identity.path_ids, self.identity)

    def deflated_gain(self, trade_id: str, paths: DomesticGaussianPaths) -> np.ndarray:
        """Return discounted marks plus paid EUR flows, discounted exactly once."""
        if (not isinstance(paths, DomesticGaussianPaths) or paths.identity != self.identity
                or paths.grid.calendar_dates != self.dates
                or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or paths.model_fingerprints != self.model_fingerprints
                or paths.curve_fingerprints != self.curve_fingerprints
                or _path_arrays_fingerprint(paths) != self.path_arrays_fingerprint
                or trade_id not in self.marks_eur):
            raise ValueError("deflated gains require the exact source-priced path arrays")
        deflator = paths.domestic_deflator
        result = self.marks_eur[trade_id] * deflator + np.cumsum(self.paid_eur[trade_id] * deflator, axis=0)
        result.setflags(write=False)
        return result


def _path_arrays_fingerprint(paths: DomesticGaussianPaths) -> str:
    digest = sha256()
    for name in ("rate_domestic", "rate_foreign", "log_domestic_account",
                 "log_foreign_account", "log_fx_spot"):
        values = np.ascontiguousarray(getattr(paths, name), dtype=np.float64)
        digest.update(name.encode("ascii"))
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()
