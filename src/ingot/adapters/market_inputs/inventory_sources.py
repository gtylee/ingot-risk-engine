"""Request-local immutable file and quote inputs for configured inventories."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any, TypeVar
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_market_csv import _ore_quote_records, _select_ore_quotes
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.sensitivity.types import UnsupportedSensitivityError

_T = TypeVar("_T")


class InventorySources:
    """Reuse raw inputs, never selections, fixing policy, or built markets.

    The renderer creates one instance per report. Each quote grammar validates
    the same bound bytes independently, and each family selects its own records.
    """

    def __init__(self) -> None:
        self._files: dict[Path, BoundSourceFile] = {}
        self._records: dict[tuple[Path, Callable], tuple[Any, ...]] = {}

    def bind(self, path: Path, label: str) -> BoundSourceFile:
        path = Path(path)
        if path not in self._files:
            self._files[path] = bind_source_file(path, label)
        return self._files[path]

    def xml(self, path: Path, label: str) -> ET.Element:
        # Return distinct mutable XML trees to independent semantic consumers.
        return ET.fromstring(self.bind(path, label).contents)

    def quote_records(self, path: Path, parser: Callable[[Path, str], Iterable[_T]]) -> tuple[_T, ...]:
        key = Path(path), parser
        if key not in self._records:
            bound = self.bind(path, "market data")
            try:
                raw = bound.contents.decode("utf-8")
            except UnicodeError as exc:
                raise ValueError("ORE market quote source is unavailable or not UTF-8") from exc
            self._records[key] = tuple(parser(path, raw))
        return self._records[key]

    def market_quotes(self, path: Path, asof: date, selected: set[str], *, require_all: bool = True):
        return _select_ore_quotes(path, self.quote_records(path, _ore_quote_records),
                                  asof, selected, require_all=require_all)

    def require_current(self) -> None:
        for path, bound in self._files.items():
            current = bind_source_file(path, "configured inventory input")
            if current != bound:
                raise UnsupportedSensitivityError(f"configured inventory source changed: {path.name}")
