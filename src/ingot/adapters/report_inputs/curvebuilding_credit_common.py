"""Strict market quote access shared by raw CurveBuilding credit adapters."""
from __future__ import annotations

from datetime import date

from ingot.adapters.market_inputs.credit_quote_index import CreditQuoteIndex


def read_credit_quotes(raw: bytes, required: set[str], asof: date) -> dict[str, float]:
    """Read selected rows; allow identical repeats and reject conflicting values."""
    return CreditQuoteIndex(raw, required, asof).read(required)


__all__ = ["read_credit_quotes"]
