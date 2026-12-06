"""Read raw ORE fixing inputs at the source boundary."""
from __future__ import annotations

from datetime import date, datetime
import math

from ingot.errors import UnsupportedInputError
from ingot.domain import RunRequest


def read_selected_fixings(request: RunRequest) -> dict[tuple[str, date], float]:
    path = request.fixing_data_file
    if path is None or not path.exists():
        return {}
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("fixing input must be a regular raw file")
    result: dict[tuple[str, date], float] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise UnsupportedInputError(f"invalid fixing record on line {line_no}")
        try:
            fixing_date = datetime.strptime(fields[0], "%Y%m%d").date()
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
    return result


__all__ = ["read_selected_fixings"]
