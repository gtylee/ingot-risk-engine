"""Canonical physical native curve quote and dated zero-node identities."""
from __future__ import annotations

from datetime import date

from ingot.risk_factors.types import RiskFactorKey


def native_zero_node_factor(curve_id: str, pillar: date) -> RiskFactorKey:
    """Continuously compounded zero rate at one explicitly supplied curve knot."""
    if type(pillar) is not date:
        raise ValueError("zero-node pillar must be a calendar date")
    return RiskFactorKey("ZERO_RATE", curve_id, {"date": pillar})


def native_quote_factor(curve_id: str, quote_id: str) -> RiskFactorKey:
    """Raw decimal-rate quote within one explicit curve bootstrap recipe."""
    if not isinstance(quote_id, str) or not quote_id.strip():
        raise ValueError("quote identity is required")
    return RiskFactorKey("CURVE_QUOTE", curve_id, {"quote": quote_id.strip()})


__all__ = ["native_zero_node_factor", "native_quote_factor"]
