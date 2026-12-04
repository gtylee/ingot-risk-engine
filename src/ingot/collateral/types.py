"""Typed inputs and outputs for bilateral same-currency cash collateral.

Margin state uses ``[date,path]`` arrays and shares the scenario identity and
currency of the raw marks. Paid cashflows and explicit accumulation factors form
a raw, identified MPOR-gap input. Collateralized closeout output also remains
raw. The separate ``ingot.exposure.closeout`` adapter can divide it by the exact
closeout-date numeraire and retain default probabilities at default dates; its
``DeflatedCloseoutPaths`` are not the general exposure profiles accepted by the
CVA/DVA kernel.
"""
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
    """Scalar cash-VM terms for an already selected active CSA.

    Thresholds, minimum transfer, settlement lag and remuneration default to
    zero. Currency has no usable default and must be supplied. Inactive-CSA
    selection, directional MTAs, independent amount, haircuts and rounding are
    outside this value object.
    """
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


@dataclass(frozen=True)
class CloseoutSchedule:
    """Ordered alternative default events and corresponding closeout dates."""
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

    def __post_init__(self):
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("gap cashflow default and closeout axes must match and closeout cannot precede default")
        amounts = tuple(tuple(float(x) for x in row) for row in self.amounts)
        paths = tuple(self.path_ids)
        source_ids = tuple(self.source_payment_ids)
        included = tuple(tuple(row) for row in self.included_payment_ids)
        if not amounts or len(amounts) != len(defaults) or not paths or any(len(row) != len(paths) for row in amounts):
            raise ValueError("gap cashflow amounts must have [default event, path] dimensions")
        if any(not math.isfinite(x) for row in amounts for x in row):
            raise ValueError("gap cashflow amounts must be finite")
        if self.convention != "accumulated_to_closeout":
            raise ValueError("gap cashflow convention must be accumulated_to_closeout")
        if self.deflation_status != "raw":
            raise ValueError("gap cashflows must be raw and not numeraire-deflated")
        if (not isinstance(self.netting_set, str) or not self.netting_set.strip()
                or not isinstance(self.source_ledger_id, str) or not self.source_ledger_id.strip()
                or not isinstance(self.accumulation_policy_id, str) or not self.accumulation_policy_id.strip()
                or any(not isinstance(x, str) or not x for x in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("netting set, source ledger and explicit accumulation policy are required")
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


@dataclass(frozen=True)
class CollateralizedCloseoutPaths:
    """Raw closeout exposure and frozen collateral in ``[default,path]``.

    Default and closeout date tuples remain separate. The caller may pass this
    raw result to ``ingot.exposure.closeout.deflate_closeout_paths``, which
    requires the exact closeout-date numeraire and default probabilities keyed
    by the default dates. That adapter returns a separate deflated closeout type,
    not a general CVA/DVA exposure profile.
    """
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    raw_exposure: tuple[tuple[float, ...], ...]  # [default event, path]
    frozen_collateral: tuple[tuple[float, ...], ...]
    currency: str
    identity: ScenarioIdentity
    netting_set: str
    gap_source_ledger_id: str
    gap_source_payment_ids: tuple[str, ...]
    gap_accumulation_policy_id: str
    gap_included_payment_ids: tuple[tuple[str, ...], ...]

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
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("closeout output netting_set is required")
        source_ids = tuple(self.gap_source_payment_ids)
        included_ids = tuple(tuple(row) for row in self.gap_included_payment_ids)
        if (not isinstance(self.gap_source_ledger_id, str) or not self.gap_source_ledger_id.strip()
                or not isinstance(self.gap_accumulation_policy_id, str) or not self.gap_accumulation_policy_id.strip()
                or any(not isinstance(x, str) or not x for x in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("closeout output gap provenance is invalid")
        if (len(included_ids) != len(defaults)
                or any(any(not isinstance(x, str) or not x for x in row) or len(row) != len(set(row))
                       or any(x not in source_ids for x in row)
                       for row in included_ids)):
            raise ValueError("closeout output included payment provenance must match event axes")
        _validate_identity_currency(self.identity, self.currency)
        if len(exposure[0]) != len(self.identity.path_ids) or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("closeout output axes must match scenario identity")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "raw_exposure", exposure)
        object.__setattr__(self, "frozen_collateral", frozen)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "gap_source_payment_ids", source_ids)
        object.__setattr__(self, "gap_included_payment_ids", included_ids)
