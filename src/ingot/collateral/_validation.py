"""Shared collateral input validators."""
from __future__ import annotations

from datetime import date
from typing import Sequence
import math
from ingot.scenario_identity import ScenarioIdentity


def _ordered_dates(values: Sequence[date], name: str, *, allow_empty: bool = False):
    result = tuple(values)
    if (not result and not allow_empty) or any(type(x) is not date for x in result):
        raise ValueError(f"{name} must contain date values")
    if any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return result


def _matrix(values, rows, cols, name):
    result = tuple(tuple(float(x) for x in row) for row in values)
    if len(result) != rows or any(len(row) != cols for row in result):
        raise ValueError(f"{name} must have dimensions [{rows}, {cols}]")
    if any(not math.isfinite(x) for row in result for x in row):
        raise ValueError(f"{name} must be finite")
    return result


def _validate_identity_currency(identity: ScenarioIdentity, currency: str):
    if not isinstance(identity, ScenarioIdentity):
        raise ValueError("a valid ScenarioIdentity is required")
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise ValueError("currency must be a three-letter currency code")
    code = currency.upper()
    if code != identity.base_currency or code != identity.measure_currency:
        raise ValueError("collateral currency must match scenario base and measure currencies")
