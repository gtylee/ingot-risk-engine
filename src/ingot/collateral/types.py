"""Immutable inputs and outputs for bilateral cash variation margin paths."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class CsaTerms:
    threshold_received: float = 0.0
    threshold_posted: float = 0.0
    minimum_transfer_amount: float = 0.0
    settlement_lag_days: int = 0
    remuneration_rate: float = 0.0
    currency: str = ""

    def __post_init__(self):
        for name in ("threshold_received", "threshold_posted", "minimum_transfer_amount", "remuneration_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name != "remuneration_rate" and value < 0):
                raise ValueError(f"{name} is invalid")
            object.__setattr__(self, name, value)
        if self.remuneration_rate <= -1.0:
            raise ValueError("remuneration_rate must be greater than -1 so accrual factors stay positive")
        if type(self.settlement_lag_days) is not int or self.settlement_lag_days < 0:
            raise ValueError("settlement_lag_days must be a non-negative integer number of calendar days")
        if not self.currency:
            raise ValueError("currency is required")


@dataclass(frozen=True)
class MarginEventSchedule:
    dates: tuple[date, ...]
    call_dates: tuple[date, ...]

    def __post_init__(self):
        dates = _ordered_dates(self.dates, "dates")
        calls = _ordered_dates(self.call_dates, "call_dates", allow_empty=True)
        if calls and (calls[0] <= dates[0] or any(x not in dates for x in calls)):
            raise ValueError("margin calls must be scheduled on grid dates strictly after t0")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "call_dates", calls)


@dataclass(frozen=True)
class CollateralStatePaths:
    """Settled balance, pending transfer and target, indexed [date, path]."""
    dates: tuple[date, ...]
    settled: tuple[tuple[float, ...], ...]
    pending: tuple[tuple[float, ...], ...]
    target: tuple[tuple[float, ...], ...]
    currency: str
    identity: ScenarioIdentity | None = None


@dataclass(frozen=True)
class CloseoutSchedule:
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    gap_cashflows: tuple[tuple[float, ...], ...]  # [default event, path], cashflows on (default, closeout]

    def __post_init__(self):
        defaults = tuple(self.default_dates)
        closes = tuple(self.closeout_dates)
        if not defaults or len(defaults) != len(closes) or any(type(x) is not date for x in defaults + closes):
            raise ValueError("default and closeout dates must have matching date entries")
        if any(a >= b for a, b in zip(defaults, defaults[1:])) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("defaults must increase and each closeout must be on or after default")
        flows = tuple(tuple(float(x) for x in row) for row in self.gap_cashflows)
        if len(flows) != len(defaults) or not flows or not flows[0] or any(len(row) != len(flows[0]) for row in flows):
            raise ValueError("gap_cashflows must be [default event, path]")
        if any(not math.isfinite(x) for row in flows for x in row):
            raise ValueError("gap cashflows must be finite")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "gap_cashflows", flows)


@dataclass(frozen=True)
class CollateralizedCloseoutPaths:
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    raw_exposure: tuple[tuple[float, ...], ...]  # [default event, path]
    frozen_collateral: tuple[tuple[float, ...], ...]
    currency: str
    identity: ScenarioIdentity | None = None
