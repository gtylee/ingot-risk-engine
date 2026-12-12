"""Strict market quote access shared by raw CurveBuilding credit adapters."""
from __future__ import annotations

from datetime import date
from math import isfinite


def read_credit_quotes(raw: bytes, required: set[str], asof: date) -> dict[str, float]:
    """Read selected rows; allow identical repeats and reject conflicting values."""
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("raw market data is not UTF-8") from exc
    values: dict[str, float] = {}
    for line in lines:
        parts = line.split()
        if not parts or parts[0].startswith("#") or len(parts) < 2 or parts[1] not in required:
            continue
        if len(parts) != 3:
            raise ValueError(f"malformed market quote {parts[1]}")
        if parts[0] not in {asof.strftime("%Y%m%d"), asof.isoformat()}:
            continue
        try:
            value = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"invalid market quote {parts[1]}") from exc
        if not isfinite(value):
            raise ValueError(f"nonfinite market quote {parts[1]}")
        previous = values.get(parts[1])
        if previous is not None and previous != value:
            raise ValueError(f"conflicting duplicate market quote {parts[1]}")
        values[parts[1]] = value
    missing = required - values.keys()
    if missing:
        raise ValueError(f"missing market quote {sorted(missing)[0]}")
    return values


__all__ = ["read_credit_quotes"]
