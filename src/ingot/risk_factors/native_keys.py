"""Canonical physical native curve quote and dated zero-node identities."""
from __future__ import annotations

from datetime import date

from ingot.risk_factors.types import BuiltNodeKey, QuoteKey, RiskFactorDefinition, RiskFactorKey
import json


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


def native_zero_node_definition(curve_id: str, currency: str, pillar: date) -> RiskFactorDefinition:
    """Exact physical zero-node definition shared by preparation and quote risk."""
    return RiskFactorDefinition(
        native_zero_node_factor(curve_id, pillar), "continuous_zero_rate", "decimal_rate",
        currency, "built_curve_node", BuiltNodeKey(f"{curve_id}/{pillar.isoformat()}"),
    )


def native_quote_definition(curve_id: str, currency: str, quote_id: str) -> RiskFactorDefinition:
    """A quoted calibration rate, not a curve node or a per-bp P&L."""
    return RiskFactorDefinition(
        native_quote_factor(curve_id, quote_id), "calibration_rate_quote", "decimal_rate",
        currency, "curve_calibration_quote",
        QuoteKey(json.dumps((curve_id, quote_id), separators=(",", ":"))),
    )


__all__ = ["native_zero_node_factor", "native_quote_factor",
           "native_zero_node_definition", "native_quote_definition"]
