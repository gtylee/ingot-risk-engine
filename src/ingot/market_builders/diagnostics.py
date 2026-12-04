"""Fail-closed helper quote residual checks."""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence


def helper_residuals(rows: Sequence[Mapping[str, object]], tolerance: float = 1e-10) -> tuple[Mapping[str, object], ...]:
    """Require every built helper to reprice in its quoted rate units."""
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("helper tolerance must be positive and finite")
    if not rows:
        raise ValueError("at least one built helper is required")
    result = []
    for row in rows:
        if set(row) != {"quote_id", "kind", "pillar_date", "market_quote", "implied_quote", "residual"}:
            raise ValueError("helper diagnostic schema is incomplete")
        market, implied, residual = (float(row[key]) for key in ("market_quote", "implied_quote", "residual"))
        if any(not isfinite(value) for value in (market, implied, residual)):
            raise ValueError("helper diagnostic values must be finite")
        if abs((implied - market) - residual) > 1e-13 or abs(residual) > tolerance:
            raise ValueError(f"helper {row['quote_id']} does not reprice within {tolerance:g}")
        result.append(dict(row))
    return tuple(result)
