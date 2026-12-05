"""Typed contracts shared by risk resolution and repricing kernels."""
from __future__ import annotations

from dataclasses import dataclass

from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey


class UnsupportedSensitivityError(ValueError):
    """A requested shift has no proved repricing path in this slice."""


@dataclass(frozen=True, slots=True)
class ResolvedShift:
    key: RiskFactorKey
    label: OREFactorLabel
    source_key: QuoteKey | BuiltNodeKey
    source_role: str
    representation: str
    unit: str
    currency: str | None
    domain: str
    size: float
    kind: str
    scheme: str
