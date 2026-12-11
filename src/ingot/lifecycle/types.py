"""Immutable contracts and replay state for trade lifecycle processing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from ingot.domain import CashflowSpec, FXForward, FXSwap, Trade
from ingot.scenario_identity import ScenarioIdentity

if TYPE_CHECKING:
    from ingot.capfloor import CapFloorContract


def _calendar_date(value: date, field: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{field} must be a calendar date")


def _fixing_key(value: FixingKey | tuple[str, date]) -> FixingKey:
    if isinstance(value, FixingKey):
        return value
    if isinstance(value, tuple) and len(value) == 2:
        return FixingKey(value[0], value[1])
    raise ValueError("fixing keys must be FixingKey or (index, date) pairs")


def _fixing_values(values: Mapping[FixingKey | tuple[str, date], float], field: str) -> Mapping[FixingKey, float]:
    result: dict[FixingKey, float] = {}
    for raw_key, raw_value in values.items():
        key = _fixing_key(raw_key)
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not isfinite(raw_value):
            raise ValueError(f"{field} values must be finite numbers")
        if key in result:
            raise ValueError(f"duplicate {field} for {key.index} on {key.fixing_date}")
        result[key] = float(raw_value)
    return MappingProxyType(result)


class EventKind(str, Enum):
    FIXING = "fixing"
    EXPIRY = "expiry"
    MATURITY = "maturity"
    SETTLEMENT = "settlement"
    PAYMENT = "payment"


class FixingStatus(str, Enum):
    HISTORICAL = "historical"
    PROJECTED = "projected"
    LOCKED = "locked"


class MissingTodayFixing(str, Enum):
    REQUIRE = "require"
    PROJECT = "project"


class OffGridPolicy(str, Enum):
    REJECT = "reject"
    INSERT = "insert"


class AsOfPaymentTreatment(str, Enum):
    SETTLED = "settled"
    PENDING = "pending"


@dataclass(frozen=True, slots=True, order=True)
class CashflowId:
    trade_id: str
    leg_no: int
    cashflow_no: int

    def __post_init__(self) -> None:
        if not isinstance(self.trade_id, str) or not self.trade_id.strip():
            raise ValueError("cashflow trade_id must be non-empty")
        object.__setattr__(self, "trade_id", self.trade_id.strip())
        for name in ("leg_no", "cashflow_no"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True, order=True)
class FixingKey:
    index: str
    fixing_date: date

    def __post_init__(self) -> None:
        if not isinstance(self.index, str) or not self.index.strip():
            raise ValueError("fixing index must be non-empty")
        object.__setattr__(self, "index", self.index.strip().upper())
        _calendar_date(self.fixing_date, "fixing_date")


@dataclass(frozen=True, slots=True)
class FixingRecord:
    value: float
    status: FixingStatus
    observed_on: date
    source: str = "observation"

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not isfinite(self.value):
            raise ValueError("fixing value must be finite")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "status", FixingStatus(self.status))
        _calendar_date(self.observed_on, "observed_on")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("fixing source must be non-empty")
        object.__setattr__(self, "source", self.source.strip())


@dataclass(frozen=True, slots=True)
class FixingRequirement:
    key: FixingKey
    cashflow_id: CashflowId


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    event_id: str
    event_date: date
    kind: EventKind
    trade_id: str
    cashflow_ids: tuple[CashflowId, ...] = ()
    fixing_key: FixingKey | None = None

    def __post_init__(self) -> None:
        for name in ("event_id", "trade_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        _calendar_date(self.event_date, "event_date")
        object.__setattr__(self, "kind", EventKind(self.kind))
        ids = tuple(self.cashflow_ids)
        if any(not isinstance(value, CashflowId) for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("cashflow_ids must be unique CashflowId values")
        object.__setattr__(self, "cashflow_ids", ids)
        if self.kind == EventKind.FIXING and self.fixing_key is None:
            raise ValueError("fixing events require a fixing_key")
        if self.fixing_key is not None and self.fixing_key.fixing_date != self.event_date:
            raise ValueError("fixing event date must match its fixing key")


@dataclass(frozen=True, slots=True)
class PaidCashflow:
    cashflow_id: CashflowId
    identity: ScenarioIdentity
    path_id: int | str
    netting_set: str
    payment_date: date
    currency: str
    signed_amount: float

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("identity must be a ScenarioIdentity")
        if (isinstance(self.path_id, bool) or not isinstance(self.path_id, (int, str))
                or not any(type(self.path_id) is type(value) and self.path_id == value
                           for value in self.identity.path_ids)):
            raise ValueError("path_id must belong to the ScenarioIdentity")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("netting_set must be non-empty")
        object.__setattr__(self, "netting_set", self.netting_set.strip())
        _calendar_date(self.payment_date, "payment_date")
        ccy = self.currency.strip().upper() if isinstance(self.currency, str) else ""
        if len(ccy) != 3 or not ccy.isascii() or not ccy.isalpha():
            raise ValueError("currency must be a three-letter currency code")
        object.__setattr__(self, "currency", ccy)
        if isinstance(self.signed_amount, bool) or not isinstance(self.signed_amount, (int, float)) or not isfinite(self.signed_amount):
            raise ValueError("signed_amount must be finite")
        object.__setattr__(self, "signed_amount", float(self.signed_amount))


@dataclass(frozen=True, slots=True)
class ExerciseSettlementObligation:
    """Fixed cash obligation from a source-recorded exercise, pending or paid."""

    cashflow_id: CashflowId
    payment_date: date
    netting_set: str
    currency: str
    signed_amount: float

    def __post_init__(self) -> None:
        if not isinstance(self.cashflow_id, CashflowId):
            raise ValueError("cashflow_id must be a CashflowId")
        _calendar_date(self.payment_date, "exercise settlement payment_date")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("exercise settlement netting_set must be non-empty")
        object.__setattr__(self, "netting_set", self.netting_set.strip())
        currency = self.currency.strip().upper() if isinstance(self.currency, str) else ""
        if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
            raise ValueError("exercise settlement currency must be a three-letter code")
        object.__setattr__(self, "currency", currency)
        if isinstance(self.signed_amount, bool) or not isinstance(self.signed_amount, (int, float)) \
                or not isfinite(self.signed_amount):
            raise ValueError("exercise settlement signed_amount must be finite")
        object.__setattr__(self, "signed_amount", float(self.signed_amount))


@dataclass(frozen=True, slots=True)
class PathObservation:
    """One exact path date, with actual fixings and optional current projections."""
    observation_date: date
    fixings: Mapping[FixingKey | tuple[str, date], float]
    projected_fixings: Mapping[FixingKey | tuple[str, date], float]

    def __init__(self, observation_date: date,
                 fixings: Mapping[FixingKey | tuple[str, date], float] | None = None,
                 projected_fixings: Mapping[FixingKey | tuple[str, date], float] | None = None) -> None:
        _calendar_date(observation_date, "observation_date")
        object.__setattr__(self, "observation_date", observation_date)
        object.__setattr__(self, "fixings", _fixing_values(fixings or {}, "fixing"))
        object.__setattr__(self, "projected_fixings", _fixing_values(projected_fixings or {}, "projected fixing"))
        if any(key.fixing_date != observation_date for key in self.fixings):
            raise ValueError("actual fixing observations must be dated on the observation date")


@dataclass(frozen=True, slots=True)
class LifecyclePlan:
    asof: date
    trades: tuple[Trade, ...]
    cashflows: tuple[CashflowSpec, ...]
    capfloor_contracts: tuple[CapFloorContract, ...]
    events: tuple[LifecycleEvent, ...]
    fixing_requirements: tuple[FixingRequirement, ...]
    historical_fixings: Mapping[FixingKey, float]
    projected_fixings: Mapping[FixingKey, float]
    fx_settlement_dates: Mapping[str, date]
    missing_today_fixing: MissingTodayFixing
    off_grid_policy: OffGridPolicy
    asof_payment_treatment: AsOfPaymentTreatment
    observation_dates: tuple[date, ...]
    exercise_settlements: tuple[ExerciseSettlementObligation, ...] = ()

    def __post_init__(self) -> None:
        _calendar_date(self.asof, "asof")
        object.__setattr__(self, "trades", tuple(self.trades))
        object.__setattr__(self, "cashflows", tuple(self.cashflows))
        object.__setattr__(self, "capfloor_contracts", tuple(self.capfloor_contracts))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "fixing_requirements", tuple(self.fixing_requirements))
        settlements = tuple(self.exercise_settlements)
        if any(not isinstance(item, ExerciseSettlementObligation) for item in settlements):
            raise ValueError("exercise_settlements must contain ExerciseSettlementObligation values")
        if len({item.cashflow_id for item in settlements}) != len(settlements):
            raise ValueError("exercise settlement cashflow IDs must be unique")
        object.__setattr__(self, "exercise_settlements", settlements)
        object.__setattr__(self, "historical_fixings", MappingProxyType(dict(self.historical_fixings)))
        object.__setattr__(self, "projected_fixings", MappingProxyType(dict(self.projected_fixings)))
        settlement_dates = dict(self.fx_settlement_dates)
        if any(not isinstance(key, str) or not key.strip() for key in settlement_dates):
            raise ValueError("FX settlement dates must be keyed by non-empty trade IDs")
        for key, value in settlement_dates.items():
            _calendar_date(value, f"fx_settlement_dates[{key!r}]")
        fx_trade_ids = {component.trade_id for trade in self.trades
                        for component in (trade.components() if isinstance(trade, FXSwap) else
                                          (trade,) if isinstance(trade, FXForward) else ())}
        if set(settlement_dates) != fx_trade_ids:
            raise ValueError("each FX trade must have exactly one resolved settlement date")
        object.__setattr__(self, "fx_settlement_dates", MappingProxyType(settlement_dates))
        object.__setattr__(self, "missing_today_fixing", MissingTodayFixing(self.missing_today_fixing))
        object.__setattr__(self, "off_grid_policy", OffGridPolicy(self.off_grid_policy))
        object.__setattr__(self, "asof_payment_treatment", AsOfPaymentTreatment(self.asof_payment_treatment))
        dates = tuple(self.observation_dates)
        if not dates or tuple(sorted(set(dates))) != dates or self.asof not in dates:
            raise ValueError("observation_dates must be unique, increasing, and include asof")
        if any(d < self.asof for d in dates):
            raise ValueError("observation_dates cannot precede asof")
        event_ids = [event.event_id for event in self.events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("lifecycle event IDs must be unique")
        if any(e.event_date >= self.asof and e.event_date not in dates for e in self.events):
            raise ValueError("every at-or-after-asof event date must be on the observation grid")
        object.__setattr__(self, "observation_dates", dates)

    @property
    def semantic_digest(self) -> str:
        """Digest resolved terms, policies, histories, and exact replay events."""
        payload = (
            self.asof,
            self.trades,
            self.cashflows,
            self.capfloor_contracts,
            self.exercise_settlements,
            self.events,
            self.fixing_requirements,
            tuple(sorted(self.historical_fixings.items())),
            tuple(sorted(self.projected_fixings.items())),
            tuple(sorted(self.fx_settlement_dates.items())),
            self.missing_today_fixing.value,
            self.off_grid_policy.value,
            self.asof_payment_treatment.value,
            self.observation_dates,
        )
        return sha256(repr(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LifecycleState:
    asof: date
    current_date: date
    identity: ScenarioIdentity
    path_id: int | str
    plan_digest: str
    fixings: Mapping[FixingKey, FixingRecord]
    remaining_cashflow_ids: tuple[CashflowId, ...]
    paid_ledger: tuple[PaidCashflow, ...]
    processed_event_ids: frozenset[str] = frozenset()
    started: bool = False

    def __post_init__(self) -> None:
        _calendar_date(self.asof, "asof")
        _calendar_date(self.current_date, "current_date")
        if self.current_date < self.asof:
            raise ValueError("current_date cannot precede asof")
        if not isinstance(self.identity, ScenarioIdentity) or self.identity.clock_reference_date != self.asof:
            raise ValueError("state identity must use the lifecycle asof as its clock reference date")
        if (isinstance(self.path_id, bool) or not isinstance(self.path_id, (int, str))
                or not any(type(self.path_id) is type(value) and self.path_id == value
                           for value in self.identity.path_ids)):
            raise ValueError("path_id must belong to the ScenarioIdentity")
        if not isinstance(self.plan_digest, str) or len(self.plan_digest) != 64:
            raise ValueError("plan_digest must be a SHA-256 hex digest")
        fixings = dict(self.fixings)
        if any(not isinstance(k, FixingKey) or not isinstance(v, FixingRecord) for k, v in fixings.items()):
            raise ValueError("fixings must map FixingKey to FixingRecord")
        object.__setattr__(self, "fixings", MappingProxyType(fixings))
        remaining = tuple(self.remaining_cashflow_ids)
        if len(remaining) != len(set(remaining)):
            raise ValueError("remaining cashflow IDs must be unique")
        object.__setattr__(self, "remaining_cashflow_ids", remaining)
        ledger = tuple(self.paid_ledger)
        if any(not isinstance(row, PaidCashflow) or row.identity != self.identity
               or type(row.path_id) is not type(self.path_id) or row.path_id != self.path_id
               for row in ledger):
            raise ValueError("paid ledger entries must match the state's identity and path_id")
        object.__setattr__(self, "paid_ledger", ledger)
        object.__setattr__(self, "processed_event_ids", frozenset(self.processed_event_ids))
        if not isinstance(self.started, bool):
            raise ValueError("started must be bool")


class LifecycleError(ValueError):
    """Base class for lifecycle contract and replay errors."""


class MissingFixingError(LifecycleError):
    """A required historical or realized fixing was not available."""


class OffGridEventError(LifecycleError):
    """A lifecycle event or replay observation is not exactly on its grid."""


class UnsupportedLifecycleError(LifecycleError):
    """A trade or lifecycle action is outside the supported event slice."""
