"""ORE declaration ID and tenor identity (not market-key alias inference)."""
from __future__ import annotations

import QuantLib as ql


def index_period(value: str) -> ql.Period:
    try:
        period = ql.Period(value)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"unsupported index tenor {value!r}") from exc
    if period.length() <= 0:
        raise ValueError("index tenor must be positive")
    return period


def canonical_index_tenor(value: str) -> str:
    """Pinned ORE to_string(parsePeriod), not arbitrary tenor aliases."""
    period = index_period(value)
    n = period.length()
    unit = period.units()
    if unit == ql.Days:
        weeks, days = divmod(n, 7)
        return (f"{weeks}W" if weeks else "") + (f"{days}D" if days else "")
    if unit == ql.Months:
        years, months = divmod(n, 12)
        return (f"{years}Y" if years else "") + (f"{months}M" if months else "")
    if unit == ql.Weeks:
        return f"{n}W"
    if unit == ql.Years:
        return f"{n}Y"
    raise ValueError(f"unsupported configured index tenor {value!r}")


def canonical_index_declaration_id(name: str) -> str:
    """IborIndexConvention stores the normalised declaration ID.

    Do not automatically rename literal market/fixing IDs. ORE subsequently
    looks up a selected named index exactly in the convention registry.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("index declaration ID must be non-empty")
    key = name.strip().upper()
    tokens = key.split("-")
    if len(tokens) == 3 and all(tokens):
        return f"{tokens[0]}-{tokens[1]}-{canonical_index_tenor(tokens[2])}"
    if len(tokens) == 2 and all(tokens):
        return key
    raise ValueError(f"invalid index declaration ID {name!r}")


def literal_index_tenor(value: str) -> str:
    """QuantLib io::short_period retains the parsed contractual unit."""
    period = index_period(value)
    units = {ql.Days: "D", ql.Weeks: "W", ql.Months: "M", ql.Years: "Y"}
    try:
        return f"{period.length()}{units[period.units()]}"
    except KeyError as exc:
        raise ValueError(f"unsupported selected index tenor {value!r}") from exc


__all__ = ["index_period", "canonical_index_tenor",
           "canonical_index_declaration_id", "literal_index_tenor"]
