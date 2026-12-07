"""Typed raw and numeraire-deflated symmetric-MPOR exposure paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
import re
from typing import Literal

from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter
from ._validation import _ordered_dates, _matrix, _validate_identity_currency


@dataclass(frozen=True)
class MporCloseoutHorizon:
    """Calendar horizon from default date to contractual closeout date.

    This type is separate from ``CsaTerms.settlement_lag_days``, which dates
    pending collateral transfers from each margin call.
    """

    source_period: str
    calendar_days: int

    def __post_init__(self):
        if not isinstance(self.source_period, str) or not self.source_period.strip():
            raise ValueError("MPOR closeout source period is required")
        if type(self.calendar_days) is not int or self.calendar_days <= 0:
            raise ValueError("MPOR closeout horizon must be a positive calendar-day count")
        period = self.source_period.strip().upper()
        match = re.fullmatch(r"([1-9][0-9]*)([DW])", period)
        if match is None:
            raise ValueError("MPOR closeout period must be an explicit day or week period")
        expected = int(match.group(1)) * (7 if match.group(2) == "W" else 1)
        if self.calendar_days != expected:
            raise ValueError("MPOR closeout period and calendar_days disagree")
        object.__setattr__(self, "source_period", period)

    def closeout_date(self, default_date: date) -> date:
        if type(default_date) is not date:
            raise ValueError("default_date must be an exact date")
        return default_date + timedelta(days=self.calendar_days)


@dataclass(frozen=True)
class RawSymmetricMporPaths:
    """Raw same-currency exposure at default, before numeraire deflation.

    Matrices are ``[default event, path]``. Exposure is the default-date raw
    netting-set mark less collateral already settled at that date. Pending VM
    is retained for audit but excluded from exposure. With ``BothPay``, gap
    cashflows are recorded as excluded and never added to the exposure.
    """

    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    closeout_horizon: MporCloseoutHorizon
    raw_exposure: tuple[tuple[float, ...], ...]
    frozen_settled_collateral: tuple[tuple[float, ...], ...]
    pending_vm: tuple[tuple[float, ...], ...]
    excluded_gap_amounts: tuple[tuple[float, ...], ...]
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity
    netting_set: str
    cashflow_mode: Literal["BothPay"] = "BothPay"
    gap_source_ledger_id: str | None = None
    gap_source_payment_ids: tuple[str, ...] = ()
    gap_excluded_payment_ids: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("symmetric MPOR paths require ScenarioIdentity")
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        if not isinstance(self.closeout_horizon, MporCloseoutHorizon):
            raise TypeError("typed MporCloseoutHorizon is required")
        if len(defaults) != len(closes) or any(d >= c for d, c in zip(defaults, closes)):
            raise ValueError("each symmetric-MPOR closeout date must follow its default date")
        if any((close - default).days != self.closeout_horizon.calendar_days
               for default, close in zip(defaults, closes)):
            raise ValueError("closeout dates must match the independent default-to-closeout horizon")
        paths = tuple(self.path_ids)
        if paths != self.identity.path_ids:
            raise ValueError("symmetric-MPOR path ordering must match scenario identity")
        exposure = _matrix(self.raw_exposure, len(defaults), len(paths), "raw exposure")
        settled = _matrix(self.frozen_settled_collateral, len(defaults), len(paths),
                          "frozen settled collateral")
        pending = _matrix(self.pending_vm, len(defaults), len(paths), "pending VM")
        excluded_amounts = _matrix(self.excluded_gap_amounts, len(defaults), len(paths),
                                   "excluded gap amounts")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        _validate_identity_currency(self.identity, code)
        clock = canonical_day_counter(self.clock_id)
        if clock != self.identity.day_counter:
            raise ValueError("symmetric-MPOR clock must match scenario identity")
        if defaults[0] < self.identity.clock_reference_date:
            raise ValueError("symmetric-MPOR dates precede the scenario reference date")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("symmetric-MPOR netting_set is required")
        if self.cashflow_mode != "BothPay":
            raise ValueError("symmetric-MPOR cashflow mode must be BothPay")

        source_ids = tuple(self.gap_source_payment_ids)
        excluded_ids = tuple(tuple(row) for row in self.gap_excluded_payment_ids)
        if (len(excluded_ids) != len(defaults)
                or any(any(not isinstance(x, str) or not x for x in row)
                       or len(row) != len(set(row))
                       or any(x not in source_ids for x in row)
                       for row in excluded_ids)):
            raise ValueError("excluded gap payment IDs must match default events and source IDs")
        if any(not isinstance(x, str) or not x for x in source_ids) or len(set(source_ids)) != len(source_ids):
            raise ValueError("gap source payment IDs must be unique non-empty strings")
        ledger_id = self.gap_source_ledger_id
        if ledger_id is not None and (not isinstance(ledger_id, str) or not ledger_id.strip()):
            raise ValueError("gap source ledger ID must be non-empty when supplied")
        if ledger_id is None and (source_ids or any(excluded_ids)
                                  or any(x != 0 for row in excluded_amounts for x in row)):
            raise ValueError("gap values and IDs require a source ledger ID")

        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "raw_exposure", exposure)
        object.__setattr__(self, "frozen_settled_collateral", settled)
        object.__setattr__(self, "pending_vm", pending)
        object.__setattr__(self, "excluded_gap_amounts", excluded_amounts)
        object.__setattr__(self, "currency", code)
        object.__setattr__(self, "clock_id", clock)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "gap_source_payment_ids", source_ids)
        object.__setattr__(self, "gap_excluded_payment_ids", excluded_ids)


@dataclass(frozen=True)
class DeflatedSymmetricMporPaths:
    """Symmetric-MPOR paths divided by ``N(default_date)`` exactly once.

    ``raw_paths`` retains all source-currency amounts. These fields are the
    corresponding numeraire-deflated values. ``default_numeraires`` records
    the exact positive divisor used for every event/path cell.
    """

    raw_paths: RawSymmetricMporPaths
    reference_numeraires: tuple[float, ...]
    default_numeraires: tuple[tuple[float, ...], ...]
    deflated_exposure: tuple[tuple[float, ...], ...]
    deflated_frozen_settled_collateral: tuple[tuple[float, ...], ...]
    deflated_pending_vm: tuple[tuple[float, ...], ...]
    deflation_convention: Literal["numeraire_at_default"] = "numeraire_at_default"

    def __post_init__(self):
        if not isinstance(self.raw_paths, RawSymmetricMporPaths):
            raise TypeError("DeflatedSymmetricMporPaths requires typed raw paths")
        if self.deflation_convention != "numeraire_at_default":
            raise ValueError("symmetric-MPOR deflation must use the default-date numeraire")
        raw = self.raw_paths
        paths, events = len(raw.path_ids), len(raw.default_dates)
        reference_numeraires = tuple(float(value) for value in self.reference_numeraires)
        if (len(reference_numeraires) != paths
                or any(not math.isfinite(value) or value <= 0 for value in reference_numeraires)
                or any(not math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12)
                       for value in reference_numeraires)):
            raise ValueError("symmetric-MPOR numeraire paths must be normalized to N(0)=1")
        numeraires = _matrix(self.default_numeraires, events, paths, "default numeraires")
        if any(value <= 0 for row in numeraires for value in row):
            raise ValueError("default numeraires must be positive")
        exposure = _matrix(self.deflated_exposure, events, paths, "deflated exposure")
        settled = _matrix(self.deflated_frozen_settled_collateral, events, paths,
                          "deflated frozen settled collateral")
        pending = _matrix(self.deflated_pending_vm, events, paths, "deflated pending VM")
        for raw_values, deflated_values, label in (
            (raw.raw_exposure, exposure, "exposure"),
            (raw.frozen_settled_collateral, settled, "frozen settled collateral"),
            (raw.pending_vm, pending, "pending VM"),
        ):
            for event in range(events):
                for path in range(paths):
                    expected = raw_values[event][path] / numeraires[event][path]
                    if not math.isclose(deflated_values[event][path], expected,
                                        rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError(f"deflated {label} must equal its raw value divided once by N(default)")
        object.__setattr__(self, "reference_numeraires", reference_numeraires)
        object.__setattr__(self, "default_numeraires", numeraires)
        object.__setattr__(self, "deflated_exposure", exposure)
        object.__setattr__(self, "deflated_frozen_settled_collateral", settled)
        object.__setattr__(self, "deflated_pending_vm", pending)

    @property
    def default_dates(self) -> tuple[date, ...]:
        return self.raw_paths.default_dates

    @property
    def closeout_dates(self) -> tuple[date, ...]:
        return self.raw_paths.closeout_dates

    @property
    def currency(self) -> str:
        return self.raw_paths.currency

    @property
    def clock_id(self) -> str:
        return self.raw_paths.clock_id

    @property
    def path_ids(self) -> tuple[int | str, ...]:
        return self.raw_paths.path_ids

    @property
    def identity(self) -> ScenarioIdentity:
        return self.raw_paths.identity

    @property
    def netting_set(self) -> str:
        return self.raw_paths.netting_set

    @property
    def cashflow_mode(self) -> str:
        return self.raw_paths.cashflow_mode

    @property
    def gap_source_ledger_id(self) -> str | None:
        return self.raw_paths.gap_source_ledger_id

    @property
    def gap_excluded_payment_ids(self) -> tuple[tuple[str, ...], ...]:
        return self.raw_paths.gap_excluded_payment_ids
