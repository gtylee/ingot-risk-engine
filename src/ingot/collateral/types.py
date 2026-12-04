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
        currency = self.currency.upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        object.__setattr__(self, "currency", currency)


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

    def __post_init__(self):
        dates = _ordered_dates(self.dates, "dates")
        settled = _matrix(self.settled, len(dates), len(self.settled[0]) if self.settled else 0, "settled")
        pending = _matrix(self.pending, len(dates), len(settled[0]), "pending")
        target = _matrix(self.target, len(dates), len(settled[0]), "target")
        currency = self.currency.upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        if self.identity is not None:
            _validate_identity_currency(self.identity, self.currency)
            if len(settled[0]) != len(self.identity.path_ids) or dates[0] != self.identity.clock_reference_date:
                raise ValueError("collateral state axes must match scenario identity")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "settled", settled)
        object.__setattr__(self, "pending", pending)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True)
class CloseoutSchedule:
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]

    def __post_init__(self):
        defaults = tuple(self.default_dates)
        closes = tuple(self.closeout_dates)
        if not defaults or len(defaults) != len(closes) or any(type(x) is not date for x in defaults + closes):
            raise ValueError("default and closeout dates must have matching date entries")
        if (any(a >= b for a, b in zip(defaults, defaults[1:]))
                or any(a >= b for a, b in zip(closes, closes[1:]))
                or any(d > c for d, c in zip(defaults, closes))):
            raise ValueError("defaults must increase and each closeout must be on or after default")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)


def _validate_identity_currency(identity: ScenarioIdentity, currency: str):
    if not isinstance(identity, ScenarioIdentity):
        raise ValueError("a valid ScenarioIdentity is required")
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise ValueError("currency must be a three-letter currency code")
    code = currency.upper()
    if code != identity.base_currency or code != identity.measure_currency:
        raise ValueError("collateral currency must match scenario base and measure currencies")


@dataclass(frozen=True)
class GapCashflowPaths:
    """Raw net gap cashflows accumulated to closeout, indexed [default event, path]."""
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    amounts: tuple[tuple[float, ...], ...]
    currency: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity
    convention: str
    deflation_status: str

    def __post_init__(self):
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("gap cashflow default and closeout axes must match and closeout cannot precede default")
        amounts = tuple(tuple(float(x) for x in row) for row in self.amounts)
        paths = tuple(self.path_ids)
        if not amounts or len(amounts) != len(defaults) or not paths or any(len(row) != len(paths) for row in amounts):
            raise ValueError("gap cashflow amounts must have [default event, path] dimensions")
        if any(not math.isfinite(x) for row in amounts for x in row):
            raise ValueError("gap cashflow amounts must be finite")
        if self.convention != "accumulated_to_closeout":
            raise ValueError("gap cashflow convention must be accumulated_to_closeout")
        if self.deflation_status != "raw":
            raise ValueError("gap cashflows must be raw and not numeraire-deflated")
        _validate_identity_currency(self.identity, self.currency)
        if paths != self.identity.path_ids or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("gap cashflow axes must match scenario path order and reference date")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "amounts", amounts)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())


@dataclass(frozen=True)
class CollateralizedCloseoutPaths:
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    raw_exposure: tuple[tuple[float, ...], ...]  # [default event, path]
    frozen_collateral: tuple[tuple[float, ...], ...]
    currency: str
    identity: ScenarioIdentity

    def __post_init__(self):
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("closeout output dates must have matching event axes")
        exposure = tuple(tuple(float(x) for x in row) for row in self.raw_exposure)
        frozen = tuple(tuple(float(x) for x in row) for row in self.frozen_collateral)
        if (len(exposure) != len(defaults) or len(frozen) != len(defaults) or not exposure
                or not exposure[0] or any(len(row) != len(exposure[0]) for row in exposure + frozen)):
            raise ValueError("closeout outputs must have matching [default event, path] dimensions")
        if any(not math.isfinite(x) for row in exposure + frozen for x in row):
            raise ValueError("closeout outputs must be finite")
        _validate_identity_currency(self.identity, self.currency)
        if len(exposure[0]) != len(self.identity.path_ids) or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("closeout output axes must match scenario identity")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "raw_exposure", exposure)
        object.__setattr__(self, "frozen_collateral", frozen)
        object.__setattr__(self, "currency", self.currency.upper())
