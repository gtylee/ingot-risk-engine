"""Closeout-date numeraire deflation without a second discounting step."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math

from ingot.collateral.types import CollateralizedCloseoutPaths
from ingot.scenario_identity import ScenarioIdentity
from .kernels import NumerairePaths


def _ordered_dates(values, name):
    result = tuple(values)
    if not result or any(type(d) is not date for d in result):
        raise ValueError(f"{name} must contain date values")
    if any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return result


@dataclass(frozen=True)
class DefaultProbabilityIncrements:
    """Default probability mass indexed by exact default date t."""
    dates: tuple[date, ...]
    increments: tuple[float, ...]
    obligor: str
    role: str
    identity: ScenarioIdentity

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("default probability increments require ScenarioIdentity")
        if not isinstance(self.obligor, str) or not self.obligor.strip():
            raise ValueError("default probability obligor is required")
        if self.role not in {"counterparty", "own"}:
            raise ValueError("default probability role must be counterparty or own")
        dates = _ordered_dates(self.dates, "default probability dates")
        values = tuple(float(x) for x in self.increments)
        if len(values) != len(dates) or any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
            raise ValueError("default probability increments must be finite values in [0, 1]")
        if sum(values) > 1.0 + 1e-12:
            raise ValueError("default probability increments cannot sum above one")
        if dates[0] < self.identity.clock_reference_date:
            raise ValueError("default probability dates precede scenario reference date")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "increments", values)


@dataclass(frozen=True)
class DeflatedCloseoutPaths:
    """Raw closeout paths divided by N(tau), retaining PD increments at t."""
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    deflation_dates: tuple[date, ...]
    values: tuple[tuple[float, ...], ...]  # [default event, path], per numeraire at closeout
    currency: str
    netting_set: str
    gap_source_ledger_id: str
    gap_source_payment_ids: tuple[str, ...]
    gap_accumulation_policy_id: str
    gap_included_payment_ids: tuple[tuple[str, ...], ...]
    identity: ScenarioIdentity
    counterparty_default_probabilities: DefaultProbabilityIncrements
    own_default_probabilities: DefaultProbabilityIncrements
    deflation_convention: str = "numeraire_at_closeout"

    def __post_init__(self):
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("deflated closeout paths require ScenarioIdentity")
        if (not isinstance(self.counterparty_default_probabilities, DefaultProbabilityIncrements)
                or not isinstance(self.own_default_probabilities, DefaultProbabilityIncrements)):
            raise TypeError("typed counterparty and own DefaultProbabilityIncrements are required")
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        deflation_dates = _ordered_dates(self.deflation_dates, "deflation_dates")
        values = tuple(tuple(float(x) for x in row) for row in self.values)
        if len(defaults) != len(closes) or any(d > c for d, c in zip(defaults, closes)):
            raise ValueError("default and closeout date axes must match")
        if deflation_dates != closes:
            raise ValueError("closeout paths must be deflated on the closeout date axis tau")
        if len(values) != len(defaults) or not values or not values[0] or any(len(row) != len(values[0]) for row in values):
            raise ValueError("deflated closeout values must have [default event, path] dimensions")
        if any(not math.isfinite(x) for row in values for x in row):
            raise ValueError("deflated closeout values must be finite")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        if (len(code) != 3 or not code.isascii() or not code.isalpha()
                or code != self.identity.base_currency or code != self.identity.measure_currency):
            raise ValueError("deflated closeout currency must match scenario base and measure currencies")
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("deflated closeout netting_set is required")
        source_ids = tuple(self.gap_source_payment_ids)
        included_ids = tuple(tuple(row) for row in self.gap_included_payment_ids)
        if (not isinstance(self.gap_source_ledger_id, str) or not self.gap_source_ledger_id.strip()
                or not isinstance(self.gap_accumulation_policy_id, str) or not self.gap_accumulation_policy_id.strip()
                or any(not isinstance(x, str) or not x for x in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("deflated closeout gap provenance is invalid")
        if (len(included_ids) != len(defaults)
                or any(any(not isinstance(x, str) or not x for x in row) or len(row) != len(set(row))
                       or any(x not in source_ids for x in row)
                       for row in included_ids)):
            raise ValueError("deflated closeout included payment provenance must match event axes")
        if len(values[0]) != len(self.identity.path_ids) or defaults[0] < self.identity.clock_reference_date:
            raise ValueError("deflated closeout axes must match scenario identity")
        cp_pd, own_pd = self.counterparty_default_probabilities, self.own_default_probabilities
        if (cp_pd.identity != self.identity or own_pd.identity != self.identity
                or cp_pd.dates != defaults or own_pd.dates != defaults):
            raise ValueError("counterparty and own default probabilities must match identity and default date axis t")
        if cp_pd.role != "counterparty" or own_pd.role != "own" or cp_pd.obligor == own_pd.obligor:
            raise ValueError("default probability obligors and roles must identify independent parties")
        if self.deflation_convention != "numeraire_at_closeout":
            raise ValueError("deflation convention must be numeraire_at_closeout")
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "deflation_dates", deflation_dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "currency", code)
        object.__setattr__(self, "gap_source_payment_ids", source_ids)
        object.__setattr__(self, "gap_included_payment_ids", included_ids)


@dataclass(frozen=True)
class CloseoutCreditAdjustment:
    """Unilateral CVA/DVA totals from pathwise deflated closeout exposure."""
    default_dates: tuple[date, ...]
    closeout_dates: tuple[date, ...]
    cva_by_default: tuple[float, ...]
    dva_by_default: tuple[float, ...]
    cva: float
    dva: float
    counterparty_recovery: float
    own_recovery: float
    counterparty_obligor: str
    own_obligor: str
    currency: str
    netting_set: str
    identity: ScenarioIdentity
    gap_source_ledger_id: str
    gap_source_payment_ids: tuple[str, ...]
    gap_accumulation_policy_id: str
    gap_included_payment_ids: tuple[tuple[str, ...], ...]
    credit_provenance: str | None = None

    def __post_init__(self):
        defaults = _ordered_dates(self.default_dates, "default_dates")
        closes = _ordered_dates(self.closeout_dates, "closeout_dates")
        cva_terms = tuple(float(x) for x in self.cva_by_default)
        dva_terms = tuple(float(x) for x in self.dva_by_default)
        recoveries = (float(self.counterparty_recovery), float(self.own_recovery))
        cva, dva = float(self.cva), float(self.dva)
        if (len(defaults) != len(closes) or len(defaults) != len(cva_terms)
                or any(d > c for d, c in zip(defaults, closes))
                or not cva_terms or len(cva_terms) != len(dva_terms)
                or any(not math.isfinite(x) or x < 0 for x in cva_terms + dva_terms)):
            raise ValueError("closeout credit dates and terms must have matching finite non-negative event axes")
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in recoveries):
            raise ValueError("recoveries must lie in [0, 1]")
        if (not isinstance(self.counterparty_obligor, str) or not self.counterparty_obligor.strip()
                or not isinstance(self.own_obligor, str) or not self.own_obligor.strip()
                or self.counterparty_obligor == self.own_obligor):
            raise ValueError("closeout credit adjustment requires distinct obligors")
        if not math.isfinite(cva) or not math.isfinite(dva):
            raise ValueError("closeout credit totals must be finite")
        if not math.isclose(cva, math.fsum(cva_terms), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("CVA must equal the sum of per-default terms")
        if not math.isclose(dva, math.fsum(dva_terms), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("DVA must equal the sum of per-default terms")
        if not isinstance(self.identity, ScenarioIdentity):
            raise ValueError("closeout credit adjustment requires ScenarioIdentity")
        code = self.currency.upper() if isinstance(self.currency, str) else ""
        if code != self.identity.base_currency or code != self.identity.measure_currency:
            raise ValueError("credit adjustment currency must match scenario identity")
        source_ids = tuple(self.gap_source_payment_ids)
        if (not isinstance(self.netting_set, str) or not self.netting_set.strip()
                or not isinstance(self.gap_source_ledger_id, str) or not self.gap_source_ledger_id.strip()
                or not isinstance(self.gap_accumulation_policy_id, str) or not self.gap_accumulation_policy_id.strip()
                or any(not isinstance(x, str) or not x for x in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("closeout credit provenance is required")
        included_ids = tuple(tuple(row) for row in self.gap_included_payment_ids)
        if (len(included_ids) != len(cva_terms)
                or any(any(not isinstance(x, str) or not x for x in row) or len(row) != len(set(row))
                       or any(x not in source_ids for x in row)
                       for row in included_ids)):
            raise ValueError("closeout credit payment provenance must match event axes")
        if defaults[0] < self.identity.clock_reference_date:
            raise ValueError("closeout credit dates precede scenario reference date")
        if self.credit_provenance is not None and (not isinstance(self.credit_provenance, str)
                                                   or not self.credit_provenance.strip()):
            raise ValueError("credit provenance must be a non-empty string when supplied")
        object.__setattr__(self, "cva_by_default", cva_terms)
        object.__setattr__(self, "dva_by_default", dva_terms)
        object.__setattr__(self, "cva", cva)
        object.__setattr__(self, "dva", dva)
        object.__setattr__(self, "default_dates", defaults)
        object.__setattr__(self, "closeout_dates", closes)
        object.__setattr__(self, "counterparty_recovery", recoveries[0])
        object.__setattr__(self, "own_recovery", recoveries[1])
        object.__setattr__(self, "currency", code)
        object.__setattr__(self, "gap_source_payment_ids", source_ids)
        object.__setattr__(self, "gap_included_payment_ids", included_ids)


def deflate_closeout_values(
    raw: CollateralizedCloseoutPaths,
    numeraires: NumerairePaths,
) -> tuple[tuple[float, ...], ...]:
    """Divide raw closeout values by exact N(tau), without any credit law.

    This shared arithmetic also serves a named-default stress, for which no
    marginal default probabilities, survival curve or second discounting are
    needed.
    """
    if not isinstance(raw, CollateralizedCloseoutPaths):
        raise TypeError("raw CollateralizedCloseoutPaths are required")
    if not isinstance(numeraires, NumerairePaths):
        raise TypeError("typed NumerairePaths are required")
    if raw.identity != numeraires.identity:
        raise ValueError("closeout and numeraire scenario identities must match")
    if numeraires.dates[0] != raw.identity.clock_reference_date:
        raise ValueError("numeraire grid must start at the scenario clock reference date")
    if len(raw.raw_exposure[0]) != len(numeraires.path_ids) or numeraires.path_ids != raw.identity.path_ids:
        raise ValueError("closeout and numeraire path ordering must match scenario identity")
    index = {day: i for i, day in enumerate(numeraires.dates)}
    if any(day not in index for day in raw.closeout_dates):
        raise ValueError("every closeout date tau must exist on the exact numeraire grid")
    values = tuple(tuple(raw.raw_exposure[event][path] / numeraires.values[path][index[closeout]]
                         for path in range(len(numeraires.path_ids)))
                   for event, closeout in enumerate(raw.closeout_dates))
    if any(not math.isfinite(value) for row in values for value in row):
        raise ValueError("deflated closeout values must be finite")
    return values


def deflate_closeout_paths(
    raw: CollateralizedCloseoutPaths,
    numeraires: NumerairePaths,
    counterparty_default_probabilities: DefaultProbabilityIncrements,
    own_default_probabilities: DefaultProbabilityIncrements,
) -> DeflatedCloseoutPaths:
    """Deflate raw closeout values by each path's exact N(tau), retaining dPD(t).

    No discount curve is accepted or applied. This output is already in
    numeraire-deflated units and must not be discounted a second time.
    """
    if not isinstance(raw, CollateralizedCloseoutPaths):
        raise TypeError("raw CollateralizedCloseoutPaths are required")
    if not isinstance(numeraires, NumerairePaths):
        raise TypeError("typed NumerairePaths are required")
    if not isinstance(counterparty_default_probabilities, DefaultProbabilityIncrements) or not isinstance(own_default_probabilities, DefaultProbabilityIncrements):
        raise TypeError("typed counterparty and own DefaultProbabilityIncrements are required")
    if raw.identity != numeraires.identity or raw.identity != counterparty_default_probabilities.identity or raw.identity != own_default_probabilities.identity:
        raise ValueError("closeout, numeraire and default probability scenario identities must match")
    if (counterparty_default_probabilities.dates != raw.default_dates
            or own_default_probabilities.dates != raw.default_dates):
        raise ValueError("counterparty and own default probability increments must be indexed by exact dates t")
    values = deflate_closeout_values(raw, numeraires)
    return DeflatedCloseoutPaths(
        default_dates=raw.default_dates,
        closeout_dates=raw.closeout_dates,
        deflation_dates=raw.closeout_dates,
        values=values,
        currency=raw.currency,
        netting_set=raw.netting_set,
        identity=raw.identity,
        gap_source_ledger_id=raw.gap_source_ledger_id,
        gap_source_payment_ids=raw.gap_source_payment_ids,
        gap_accumulation_policy_id=raw.gap_accumulation_policy_id,
        gap_included_payment_ids=raw.gap_included_payment_ids,
        counterparty_default_probabilities=counterparty_default_probabilities,
        own_default_probabilities=own_default_probabilities,
    )


def integrate_closeout_credit(
    paths: DeflatedCloseoutPaths,
    *,
    counterparty_recovery: float,
    own_recovery: float,
) -> CloseoutCreditAdjustment:
    """Integrate unilateral CVA/DVA with independent PD increments at default t.

    Closeout values are already divided by N(tau). Positive and negative parts
    are taken path by path before averaging; no further discount factor is used.
    """
    if not isinstance(paths, DeflatedCloseoutPaths):
        raise TypeError("DeflatedCloseoutPaths are required")
    rc, ro = float(counterparty_recovery), float(own_recovery)
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in (rc, ro)):
        raise ValueError("recoveries must lie in [0, 1]")
    cp_pd = paths.counterparty_default_probabilities
    own_pd = paths.own_default_probabilities
    if cp_pd.role != "counterparty" or own_pd.role != "own" or cp_pd.obligor == own_pd.obligor:
        raise ValueError("independent counterparty and own obligor probability increments are required")
    npaths = len(paths.values[0])
    cva_terms, dva_terms = [], []
    for event, row in enumerate(paths.values):
        epe = math.fsum(max(value, 0.0) for value in row) / npaths
        ene = math.fsum(max(-value, 0.0) for value in row) / npaths
        cva_terms.append((1.0 - rc) * epe * cp_pd.increments[event])
        dva_terms.append((1.0 - ro) * ene * own_pd.increments[event])
    return CloseoutCreditAdjustment(
        default_dates=paths.default_dates,
        closeout_dates=paths.closeout_dates,
        cva_by_default=tuple(cva_terms),
        dva_by_default=tuple(dva_terms),
        cva=math.fsum(cva_terms),
        dva=math.fsum(dva_terms),
        counterparty_recovery=rc,
        own_recovery=ro,
        counterparty_obligor=cp_pd.obligor,
        own_obligor=own_pd.obligor,
        currency=paths.currency,
        netting_set=paths.netting_set,
        identity=paths.identity,
        gap_source_ledger_id=paths.gap_source_ledger_id,
        gap_source_payment_ids=paths.gap_source_payment_ids,
        gap_accumulation_policy_id=paths.gap_accumulation_policy_id,
        gap_included_payment_ids=paths.gap_included_payment_ids,
    )
