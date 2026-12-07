"""CSA margin terms, event schedule and state paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from ingot.scenario_identity import ScenarioIdentity
from ._validation import _ordered_dates, _matrix, _validate_identity_currency


@dataclass(frozen=True)
class CsaTerms:
    """Scalar cash-VM terms for an already selected active CSA.

    Thresholds, minimum transfer, settlement lag and remuneration default to
    zero. The scalar remuneration rate is annualized and compounds daily on a
    365-day basis. Optional receive/pay spreads are subtracted according to
    settled-balance sign; a separately supplied pathwise fixing ledger can
    replace the scalar index rate. Currency has no usable default and must be
    supplied.
    Inactive-CSA selection, directional MTAs, independent amount, haircuts and
    rounding are outside this value object.
    """
    threshold_received: float = 0.0
    threshold_posted: float = 0.0
    minimum_transfer_amount: float = 0.0
    settlement_lag_days: int = 0
    remuneration_rate: float = 0.0
    currency: str = ""
    remuneration_spread_pay: float = 0.0
    remuneration_spread_receive: float = 0.0

    def __post_init__(self):
        for name in ("threshold_received", "threshold_posted", "minimum_transfer_amount",
                     "remuneration_rate", "remuneration_spread_pay",
                     "remuneration_spread_receive"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name not in (
                    "remuneration_rate", "remuneration_spread_pay",
                    "remuneration_spread_receive") and value < 0):
                raise ValueError(f"{name} is invalid")
            object.__setattr__(self, name, value)
        if self.remuneration_rate <= -365.0:
            raise ValueError("remuneration_rate must be greater than -365 so daily accrual factors stay positive")
        if type(self.settlement_lag_days) is not int or self.settlement_lag_days < 0:
            raise ValueError("settlement_lag_days must be a non-negative integer number of calendar days")
        currency = self.currency.upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        object.__setattr__(self, "currency", currency)


@dataclass(frozen=True)
class MarginEventSchedule:
    """Exact observation grid and its scheduled margin-call dates.

    Calls must be grid dates strictly after the first date; the first date is
    the opening balance anchor and never creates an automatic call.
    """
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
    """Currency amounts for settled balance, pending transfer and target.

    All three matrices use ``[date,path]``. ``identity`` is optional for the
    standalone pure ledger and is attached by the scenario-checked adapter.
    """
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
