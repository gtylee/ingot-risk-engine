"""Read raw ORE fixing inputs at the source boundary."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.errors import UnsupportedInputError
from ingot.domain import RunRequest
from ingot.adapters.market_inputs.ore_market_csv import _tokens as _ore_tokens


@dataclass(frozen=True, slots=True)
class SelectedFixingSource:
    """Parsed fixing values together with the exact input bytes' digest."""

    fixings: Mapping[tuple[str, date], float]
    source_sha256: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixings", MappingProxyType(dict(self.fixings)))
        if self.source_sha256 is not None and (
                len(self.source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_sha256)):
            raise ValueError("fixing source hash must be a lowercase SHA-256 digest")


def read_selected_fixings(request: RunRequest) -> SelectedFixingSource:
    path = request.fixing_data_file
    if path is None:
        return SelectedFixingSource({}, None)
    if path.is_symlink():
        raise UnsupportedInputError("fixing input must be a regular raw file")
    if not path.exists():
        raise UnsupportedInputError(f"configured fixing input does not exist: {path}")
    if not path.is_file():
        raise UnsupportedInputError("fixing input must be a regular raw file")
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise UnsupportedInputError(f"configured fixing input does not exist: {path}") from exc
    except OSError as exc:
        raise UnsupportedInputError(f"cannot read configured fixing input {path}: {exc}") from exc
    try:
        contents = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedInputError(f"configured fixing input is not UTF-8 text: {path}") from exc

    result: dict[tuple[str, date], float] = {}
    for line_no, line in enumerate(contents.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = _ore_tokens(line)
        if len(fields) != 3:
            raise UnsupportedInputError(f"invalid fixing record on line {line_no}")
        try:
            date_format = "%Y-%m-%d" if "-" in fields[0] else "%Y%m%d"
            fixing_date = datetime.strptime(fields[0], date_format).date()
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError(
                f"invalid fixing record on line {line_no}: {line!r}") from exc
        key = (fields[1], fixing_date)
        if key in result:
            raise UnsupportedInputError(
                f"duplicate fixing for {key[0]} on {key[1]}")
        if not math.isfinite(value):
            raise UnsupportedInputError(f"non-finite fixing on line {line_no}: {line!r}")
        result[key] = value
    return SelectedFixingSource(result, sha256(raw).hexdigest())


__all__ = ["SelectedFixingSource", "read_selected_fixings"]
