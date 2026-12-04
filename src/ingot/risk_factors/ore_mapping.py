"""Versioned conversion between semantic risk factors and ORE scenario labels."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable

from ingot.risk_factors.types import RiskFactorKey


@dataclass(frozen=True, slots=True)
class OREFactorLabel:
    """The ORE scenario triplet. ``index`` may retain an integer or full label."""

    ore_type: str
    name: str
    index: int | str

    def __post_init__(self) -> None:
        for field in ("ore_type", "name"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ORE {field} must be a non-empty string")
            object.__setattr__(self, field, value.strip())
        if isinstance(self.index, bool) or not isinstance(self.index, (int, str)):
            raise ValueError("ORE index must be an integer or string label")
        if isinstance(self.index, int) and self.index < 0:
            raise ValueError("ORE index must be non-negative")
        if isinstance(self.index, str) and not self.index.strip():
            raise ValueError("ORE index label must be non-empty")
        if isinstance(self.index, str):
            object.__setattr__(self, "index", self.index.strip())

    @property
    def sort_key(self) -> tuple[str, str, str, str]:
        return self.ore_type, self.name, type(self.index).__name__, str(self.index)


@dataclass(frozen=True, slots=True)
class ORELayoutEntry:
    label: OREFactorLabel
    key: RiskFactorKey

    def __post_init__(self) -> None:
        if not isinstance(self.label, OREFactorLabel) or not isinstance(self.key, RiskFactorKey):
            raise ValueError("ORE layout entries require an OREFactorLabel and RiskFactorKey")


@dataclass(frozen=True, slots=True, init=False)
class ORELayout:
    """Immutable, versioned ORE label mapping with one-to-one entries."""

    version: str
    entries: tuple[ORELayoutEntry, ...]
    _by_label: dict[OREFactorLabel, RiskFactorKey] = field(repr=False, compare=False)
    _by_key: dict[RiskFactorKey, OREFactorLabel] = field(repr=False, compare=False)

    def __init__(self, version: str, entries: Iterable[ORELayoutEntry]):
        if not isinstance(version, str) or not version.strip():
            raise ValueError("ORE layout version must be non-empty")
        raw_entries = tuple(entries)
        if any(not isinstance(entry, ORELayoutEntry) for entry in raw_entries):
            raise ValueError("ORE layout entries must be ORELayoutEntry values")
        ordered = tuple(sorted(raw_entries, key=lambda e: (e.label.sort_key, e.key.sort_key)))
        by_label: dict[OREFactorLabel, RiskFactorKey] = {}
        by_key: dict[RiskFactorKey, OREFactorLabel] = {}
        for entry in ordered:
            if entry.label in by_label:
                raise ValueError(f"duplicate ORE label in layout {version!r}: {entry.label}")
            if entry.key in by_key:
                raise ValueError(f"duplicate risk-factor key in layout {version!r}: {entry.key}")
            by_label[entry.label] = entry.key
            by_key[entry.key] = entry.label
        object.__setattr__(self, "version", version.strip())
        object.__setattr__(self, "entries", ordered)
        object.__setattr__(self, "_by_label", MappingProxyType(by_label))
        object.__setattr__(self, "_by_key", MappingProxyType(by_key))

    @property
    def keys(self) -> tuple[RiskFactorKey, ...]:
        return tuple(sorted(self._by_key, key=lambda key: key.sort_key))

    def encode(self, key: RiskFactorKey) -> OREFactorLabel:
        try:
            return self._by_key[key]
        except KeyError as exc:
            raise KeyError(f"risk factor {key!r} is not in ORE layout {self.version!r}") from exc

    def decode(self, ore_type: str, name: str, index: int | str) -> RiskFactorKey:
        label = OREFactorLabel(ore_type, name, index)
        try:
            return self._by_label[label]
        except KeyError as exc:
            raise KeyError(f"ORE label {label!r} is not in layout {self.version!r}") from exc
