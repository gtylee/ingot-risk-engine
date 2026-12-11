"""Closeout schedules and raw result paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from ingot.scenario_identity import ScenarioIdentity
from ._validation import _ordered_dates, _validate_identity_currency
from .gap_types import MporCashFlowMode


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
    cashflow_mode: str = MporCashFlowMode.NONE_PAY.value
    mpor_mode: str = "ActualDate"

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
        cashflow_mode = (self.cashflow_mode.value if isinstance(self.cashflow_mode, MporCashFlowMode)
                         else self.cashflow_mode)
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
        if cashflow_mode not in {mode.value for mode in MporCashFlowMode}:
            raise ValueError("closeout output MPOR cashflow mode is invalid")
        if self.mpor_mode not in {"ActualDate", "StickyDate"}:
            raise ValueError("closeout output MPOR mode must be ActualDate or StickyDate")
        if self.mpor_mode == "StickyDate" and cashflow_mode != MporCashFlowMode.NONE_PAY.value:
            raise ValueError("StickyDate closeout supports only NonePay")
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
        object.__setattr__(self, "cashflow_mode", cashflow_mode)
