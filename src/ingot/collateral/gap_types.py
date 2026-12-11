"""Paid cashflow and MPOR gap input paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from ingot.scenario_identity import ScenarioIdentity
from ._validation import _ordered_dates, _validate_identity_currency


class MporCashFlowMode(str, Enum):
    """Signed payment treatment during MPOR, following ORE's XVA modes."""

    NONE_PAY = "NonePay"
    WE_PAY = "WePay"
    THEY_PAY = "TheyPay"
    BOTH_PAY = "BothPay"


@dataclass(frozen=True)
class PaidCashflowLedger:
    """Signed paid cashflows [payment, path] from one identified netting set."""
    ledger_id: str
    netting_set: str
    payment_ids: tuple[str, ...]
    payment_dates: tuple[date, ...]
    amounts: tuple[tuple[float, ...], ...]
    currency: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("payment ledger requires ScenarioIdentity")
        ids = tuple(self.payment_ids)
        dates = tuple(self.payment_dates)
        paths = tuple(self.path_ids)
        amounts = tuple(tuple(float(x) for x in row) for row in self.amounts)
        if (not isinstance(self.ledger_id, str) or not self.ledger_id.strip()
                or not isinstance(self.netting_set, str) or not self.netting_set.strip()):
            raise ValueError("ledger_id and netting_set are required")
        if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("payment_ids must be unique strings")
        if len(dates) != len(ids) or any(type(d) is not date for d in dates) or any(a > b for a, b in zip(dates, dates[1:])):
            raise ValueError("payment dates must match payment ids and be non-decreasing")
        if not paths or paths != self.identity.path_ids or len(amounts) != len(ids):
            raise ValueError("payment ledger axes must match scenario identity")
        if any(len(row) != len(paths) for row in amounts) or any(not math.isfinite(x) for row in amounts for x in row):
            raise ValueError("payment amounts must be finite with [payment, path] dimensions")
        _validate_identity_currency(self.identity, self.currency)
        object.__setattr__(self, "payment_ids", ids)
        object.__setattr__(self, "payment_dates", dates)
        object.__setattr__(self, "amounts", amounts)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())


@dataclass(frozen=True)
class GapCashflowAccumulationFactors:
    """Caller-supplied positive gap factors in ``[default,payment,path]`` order.

    The ledger and event axes identify where factors apply; ``policy_id``
    records the caller's accumulation rule instead of letting the kernel infer
    a risk-free rate, numeraire ratio, or payment treatment.
    """
    ledger_id: str
    policy_id: str
    payment_ids: tuple[str, ...]
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    factors: tuple[tuple[tuple[float, ...], ...], ...]
    currency: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("accumulation factors require ScenarioIdentity")
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        payment_ids, paths = tuple(self.payment_ids), tuple(self.path_ids)
        factors = tuple(tuple(tuple(float(x) for x in path_row) for path_row in event_row)
                        for event_row in self.factors)
        if (not isinstance(self.ledger_id, str) or not self.ledger_id.strip()
                or not isinstance(self.policy_id, str) or not self.policy_id.strip()):
            raise ValueError("ledger_id and explicit accumulation policy_id are required")
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("accumulation default and closeout axes must match")
        if (any(not isinstance(x, str) or not x for x in payment_ids)
                or len(set(payment_ids)) != len(payment_ids)):
            raise ValueError("accumulation payment_ids must be unique strings")
        if paths != self.identity.path_ids or len(factors) != len(defaults):
            raise ValueError("accumulation factor event/path axes must match identity")
        if any(len(event) != len(payment_ids) for event in factors) or any(
            len(row) != len(paths) for event in factors for row in event
        ):
            raise ValueError("accumulation factors must have [default, payment, path] dimensions")
        if any(not math.isfinite(x) or x <= 0 for event in factors for row in event for x in row):
            raise ValueError("accumulation factors must be finite and positive")
        _validate_identity_currency(self.identity, self.currency)
        if defaults[0] < self.identity.clock_reference_date:
            raise ValueError("accumulation dates precede scenario reference date")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "payment_ids", payment_ids)
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())


@dataclass(frozen=True)
class GapCashflowPaths:
    """Raw net gap cashflows, accumulated through closeout per default/path.

    Shape is ``[default_event,path]``. Payment amounts in ``(default,closeout]``
    have already been multiplied by explicit accumulation factors and summed.
    The only accepted convention is ``accumulated_to_closeout`` and deflation
    status must be ``raw``: closeout adds each supplied sum once and does not
    convert or numeraire-deflate it.
    """
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    amounts: tuple[tuple[float, ...], ...]
    currency: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity
    convention: str
    deflation_status: str
    netting_set: str
    source_ledger_id: str
    source_payment_ids: tuple[str, ...]
    accumulation_policy_id: str
    included_payment_ids: tuple[tuple[str, ...], ...]
    cashflow_mode: str = MporCashFlowMode.NONE_PAY.value
    mpor_mode: str = "ActualDate"
    source_ledger_fingerprint: str | None = None

    def __post_init__(self):
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("gap cashflow default and closeout axes must match and closeout cannot precede default")
        amounts = tuple(tuple(float(x) for x in row) for row in self.amounts)
        paths = tuple(self.path_ids)
        source_ids = tuple(self.source_payment_ids)
        included = tuple(tuple(row) for row in self.included_payment_ids)
        cashflow_mode = (self.cashflow_mode.value if isinstance(self.cashflow_mode, MporCashFlowMode)
                         else self.cashflow_mode)
        if not amounts or len(amounts) != len(defaults) or not paths or any(len(row) != len(paths) for row in amounts):
            raise ValueError("gap cashflow amounts must have [default event, path] dimensions")
        if any(not math.isfinite(x) for row in amounts for x in row):
            raise ValueError("gap cashflow amounts must be finite")
        if self.convention != "accumulated_to_closeout":
            raise ValueError("gap cashflow convention must be accumulated_to_closeout")
        if self.deflation_status != "raw":
            raise ValueError("gap cashflows must be raw and not numeraire-deflated")
        if cashflow_mode not in {mode.value for mode in MporCashFlowMode}:
            raise ValueError("unknown MPOR cashflow mode")
        if self.mpor_mode not in {"ActualDate", "StickyDate"}:
            raise ValueError("MPOR mode must be ActualDate or StickyDate")
        if self.mpor_mode == "StickyDate" and cashflow_mode != MporCashFlowMode.NONE_PAY.value:
            raise ValueError("StickyDate MPOR supports only NonePay")
        if self.mpor_mode == "StickyDate" and (
                any(value != 0.0 for row in amounts for value in row)
                or any(included)):
            raise ValueError("StickyDate MPOR gap flows must remain in closeout marks and be counted once")
        if (not isinstance(self.netting_set, str) or not self.netting_set.strip()
                or not isinstance(self.source_ledger_id, str) or not self.source_ledger_id.strip()
                or not isinstance(self.accumulation_policy_id, str) or not self.accumulation_policy_id.strip()
                or any(not isinstance(x, str) or not x for x in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("netting set, source ledger and explicit accumulation policy are required")
        if (self.source_ledger_fingerprint is not None
                and (not isinstance(self.source_ledger_fingerprint, str)
                     or len(self.source_ledger_fingerprint) != 64
                     or any(char not in "0123456789abcdef" for char in self.source_ledger_fingerprint))):
            raise ValueError("source ledger fingerprint must be a lowercase SHA-256 digest")
        if len(included) != len(defaults) or any(
            any(not isinstance(x, str) or not x for x in row) or len(row) != len(set(row))
            for row in included
        ):
            raise ValueError("included payment IDs must be unique and match default event axes")
        if any(payment_id not in source_ids for row in included for payment_id in row):
            raise ValueError("included payment IDs must belong to the originating payment ledger")
        _validate_identity_currency(self.identity, self.currency)
        if paths != self.identity.path_ids or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("gap cashflow axes must match scenario path order and reference date")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "amounts", amounts)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "source_payment_ids", source_ids)
        object.__setattr__(self, "included_payment_ids", included)
        object.__setattr__(self, "cashflow_mode", cashflow_mode)
