"""Immutable identities for ordered input files resolved from ORE XML."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256 as _sha256
from pathlib import Path
import re


@dataclass(frozen=True, slots=True)
class PortfolioFileManifest:
    paths: tuple[Path, ...]
    sha256: tuple[str, ...]
    trade_ids: tuple[str, ...]
    duplicate_trade_ids: tuple[tuple[str, Path], ...] = ()

    def __post_init__(self) -> None:
        if (not self.paths or len(self.paths) != len(self.sha256)
                or any(not path.is_absolute() for path in self.paths)
                or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in self.sha256)
                or any(not item for item in self.trade_ids)
                or len(set(self.trade_ids)) != len(self.trade_ids)
                or any(not trade_id or path not in self.paths
                       for trade_id, path in self.duplicate_trade_ids)):
            raise ValueError("invalid ordered portfolio source manifest")

    def validate_current(self) -> None:
        for path, expected in zip(self.paths, self.sha256, strict=True):
            if path.is_symlink() or _sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"portfolio source changed during request resolution: {path.name}")


@dataclass(frozen=True, slots=True)
class MarketDataFileManifest:
    paths: tuple[Path, ...]
    sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not self.paths or len(self.paths) != len(self.sha256)
                or any(not path.is_absolute() for path in self.paths)
                or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in self.sha256)):
            raise ValueError("invalid ordered market-data source manifest")

    def validate_current(self) -> None:
        for path, expected in zip(self.paths, self.sha256, strict=True):
            if path.is_symlink() or _sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"market-data source changed during request resolution: {path.name}")


@dataclass(frozen=True, slots=True)
class FixingDataFileManifest:
    """Ordered fixing inputs; ORE keeps the first eligible duplicate record."""
    paths: tuple[Path, ...]
    sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not self.paths or len(self.paths) != len(self.sha256)
                or any(not path.is_absolute() for path in self.paths)
                or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in self.sha256)):
            raise ValueError("invalid ordered fixing source manifest")

    def validate_current(self) -> None:
        for path, expected in zip(self.paths, self.sha256, strict=True):
            if path.is_symlink() or _sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"fixing source changed during request resolution: {path.name}")
