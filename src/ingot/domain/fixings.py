"""Immutable, source-proven fixing observations selected for one request."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class FixingObservation:
    date: date
    name: str
    value: float

    def __post_init__(self) -> None:
        if (isinstance(self.date, datetime) or not isinstance(self.date, date)
                or not isinstance(self.name, str) or not self.name.strip()
                or not isfinite(self.value)):
            raise ValueError("fixing observation is invalid")


@dataclass(frozen=True, slots=True)
class FixingSelection:
    """Admitted raw observations, separate from index use and simulation state."""

    asof: date | None
    imply_todays_fixings: bool | None
    cutoff: date | None
    source_path: Path | None
    source_sha256: str | None
    observations: tuple[FixingObservation, ...]
    source_paths: tuple[Path, ...] = ()
    source_hashes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.asof is not None and (isinstance(self.asof, datetime) or not isinstance(self.asof, date))
                or self.cutoff is not None and (isinstance(self.cutoff, datetime) or not isinstance(self.cutoff, date))
                or self.imply_todays_fixings is not None and type(self.imply_todays_fixings) is not bool):
            raise ValueError("fixing selection clock is invalid")
        path = self.source_path
        if path is not None:
            if not isinstance(path, Path) or not path.is_absolute():
                raise ValueError("fixing selection source path must be absolute")
        if (self.source_sha256 is None) != (path is None):
            raise ValueError("fixing selection source path and digest must be bound together")
        if path is None and self.observations:
            raise ValueError("fixing observations require a bound source")
        if self.source_sha256 is not None and (
                len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("fixing source hash must be a lowercase SHA-256 digest")
        paths, hashes = tuple(self.source_paths), tuple(self.source_hashes)
        if paths or hashes:
            if (not paths or len(paths) != len(hashes)
                    or any(not isinstance(item, Path) for item in paths)
                    or any(not isinstance(digest, str) for digest in hashes)
                    or paths[0] != path
                    or hashes[0] != self.source_sha256
                    or any(not item.is_absolute() for item in paths)
                    or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                           for digest in hashes)):
                raise ValueError("fixing selection source list is invalid")
        elif path is not None:
            paths, hashes = (path,), (self.source_sha256,)
        rows = tuple(self.observations)
        if any(not isinstance(row, FixingObservation) for row in rows):
            raise ValueError("fixing selection observations must be typed")
        keys = [(row.name, row.date) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("fixing selection contains duplicate observations")
        if self.asof is not None:
            if self.imply_todays_fixings is None:
                raise ValueError("dated fixing selection requires an imply-today policy")
            for row in rows:
                eligible = (row.date < self.asof
                            or (row.date == self.asof and not self.imply_todays_fixings)
                            or (self.cutoff is not None and row.date <= self.cutoff))
                if not eligible:
                    raise ValueError("fixing selection contains an ineligible observation")
        elif self.cutoff is not None or self.imply_todays_fixings is not None:
            raise ValueError("fixing policy requires an as-of date")
        object.__setattr__(self, "source_path", None if path is None else path.resolve())
        object.__setattr__(self, "source_paths", tuple(item.resolve() for item in paths))
        object.__setattr__(self, "source_hashes", hashes)
        object.__setattr__(self, "observations", rows)

    @property
    def admitted_raw_fixings(self) -> Mapping[tuple[str, date], float]:
        return MappingProxyType({(row.name, row.date): row.value for row in self.observations})

    @property
    def fixings(self) -> Mapping[tuple[str, date], float]:
        """Historical and admitted as-of values available for index application.

        Raw future observations admitted by a future cutoff remain in
        ``observations`` for loader/report evidence; they are not installed as
        valuation-history fixings. Simulated fixings are separate run state.
        """
        return MappingProxyType({
            (row.name, row.date): row.value for row in self.observations
            if self.asof is None or row.date <= self.asof
        })

    def applicable_history(self, index_name: str) -> dict[date, float]:
        """Select one index directly, without rebuilding every index history."""
        if not self.source_is_unchanged():
            raise UnsupportedInputError("fixing source changed after request binding")
        result: dict[date, float] = {}
        selected = index_name.upper()
        for row in self.observations:
            if row.name.upper() != selected or (self.asof is not None and row.date > self.asof):
                continue
            fixing_date, value = row.date, row.value
            if fixing_date in result and result[fixing_date] != value:
                raise UnsupportedInputError(
                    f"conflicting fixing aliases for {index_name} on {fixing_date}")
            result.setdefault(fixing_date, value)
        return result

    def source_is_unchanged(self) -> bool:
        if self.source_path is None:
            return self.source_sha256 is None
        try:
            return all(
                not path.is_symlink() and path.is_file()
                and sha256(path.read_bytes()).hexdigest() == expected
                for path, expected in zip(self.source_paths, self.source_hashes, strict=True)
            )
        except OSError:
            return False
