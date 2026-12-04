"""Validated immutable INGOT domain values."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path


def _text(value: str, field: str, *, upper: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    value = value.strip()
    return value.upper() if upper else value


def _date(value: date, field: str) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{field} must be a calendar date")


def _finite(value: float, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")


def _currency(value: str, field: str) -> str:
    ccy = _text(value, field, upper=True)
    if len(ccy) != 3 or not ccy.isascii() or not ccy.isalpha():
        raise ValueError(f"{field} must be a three-letter currency code")
    return ccy


def _positive(value: float, field: str) -> None:
    _finite(value, field)
    if value <= 0:
        raise ValueError(f"{field} must be positive")
