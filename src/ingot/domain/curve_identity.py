"""Stable identity of explicit dated physical discount-curve source data."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from collections.abc import Sequence


def dated_curve_source_identity(curve_id: str, currency: str, day_count: str,
                                interpolation: str, extrapolate: bool, provenance: str,
                                knots: Sequence[tuple[date, float]]) -> str:
    """The canonical native DatedCurve fingerprint, shared by resolved plans."""
    payload = (curve_id, currency, day_count, interpolation, extrapolate, provenance,
               tuple((day.isoformat(), df) for day, df in knots))
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
