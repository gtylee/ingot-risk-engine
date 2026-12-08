"""Explicit native scenario, static credit and risk request/result contracts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.credit.curves import HazardRateNodes, SurvivalProbabilityNodes
from ingot.exposure.kernels import (
    TradeMarkCube, DiscountedMarkCube, ExposureProfiles, DeflatedExposureProfiles,
    NettingAssignments, XvaResult,
)
from ingot.domain.validation import _text
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.arithmetic import ShiftSpec


@dataclass(frozen=True, slots=True)
class NativeScenarioConfiguration:
    """Requested observations; future contractual fixing and payment dates join the grid.

    Path count/seed select the existing QL Steps JoeKuoD7 Sobol bridge. The
    native lane takes exact fixing events rather than ORE's coarse-grid
    pseudo-fixing policy.
    """
    observation_dates: tuple[date, ...]
    path_count: int
    seed: int
    pfe_quantile: float = 0.95

    def __post_init__(self):
        dates = tuple(self.observation_dates)
        if (len(dates) < 2 or any(type(day) is not date for day in dates)
                or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("scenario observations must strictly increase from asof")
        if type(self.path_count) is not int or not 0 < self.path_count < 2**32:
            raise ValueError("scenario path count must be a positive unsigned 32-bit integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("scenario seed must be an unsigned 32-bit integer")
        if isinstance(self.pfe_quantile, bool) or not isfinite(self.pfe_quantile) or not 0 <= self.pfe_quantile <= 1:
            raise ValueError("PFE quantile must lie in [0,1]")
        object.__setattr__(self, "observation_dates", dates)


CreditCurve = HazardRateNodes | SurvivalProbabilityNodes


@dataclass(frozen=True, slots=True)
class NativeNettingCredit:
    """Independent static default curves for one explicitly named netting set."""
    netting_set: str
    counterparty: str
    counterparty_curve: CreditCurve
    own_curve: CreditCurve
    counterparty_recovery: float
    own_recovery: float

    def __post_init__(self):
        for field in ("netting_set", "counterparty"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        if (not isinstance(self.counterparty_curve, (HazardRateNodes, SurvivalProbabilityNodes))
                or not isinstance(self.own_curve, (HazardRateNodes, SurvivalProbabilityNodes))):
            raise TypeError("credit requires typed hazard or survival nodes")
        if (self.counterparty != self.counterparty_curve.obligor
                or self.counterparty == self.own_curve.obligor
                or self.counterparty_curve.reference_date != self.own_curve.reference_date):
            raise ValueError("credit obligors and reference dates must match")
        for field in ("counterparty_recovery", "own_recovery"):
            value = getattr(self, field)
            if type(value) is bool or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("credit recoveries must lie in [0,1]")


@dataclass(frozen=True, slots=True)
class NativeCreditConfiguration:
    """Explicit uncollateralized static bilateral credit model; no FVA/CSA/MPOR."""
    netting_sets: tuple[NativeNettingCredit, ...]

    def __post_init__(self):
        sets = tuple(self.netting_sets)
        if (not sets or any(not isinstance(row, NativeNettingCredit) for row in sets)
                or len(sets) != len({row.netting_set for row in sets})):
            raise ValueError("unique explicit netting-set credit inputs are required")
        object.__setattr__(self, "netting_sets", sets)


@dataclass(frozen=True, slots=True)
class NativeSensitivityConfiguration:
    """Explicit zero-node or raw quote shifts for deterministic portfolio NPV."""
    shifts: tuple[ShiftSpec[RiskFactorKey], ...]
    cross_pairs: tuple[tuple[RiskFactorKey, RiskFactorKey], ...] = ()

    def __post_init__(self):
        shifts, pairs = tuple(self.shifts), tuple(tuple(pair) for pair in self.cross_pairs)
        if (not shifts or any(not isinstance(row, ShiftSpec) or not isinstance(row.key, RiskFactorKey)
                              for row in shifts)
                or len(shifts) != len({row.key for row in shifts})):
            raise ValueError("unique explicit semantic rate shifts required")
        object.__setattr__(self, "shifts", shifts)
        object.__setattr__(self, "cross_pairs", pairs)


@dataclass(frozen=True, slots=True)
class NativeExposureResult:
    """Raw and once-deflated marks with netting-set rather than per-trade exposure."""
    raw_cube: TradeMarkCube
    deflated_cube: DiscountedMarkCube
    assignments: NettingAssignments
    profiles: Mapping[str, ExposureProfiles]
    deflated_profiles: Mapping[str, DeflatedExposureProfiles]
    observations: tuple[date, ...]
    grid_policy: str = "observation_dates_plus_contractual_fixings_and_payments"

    def __post_init__(self):
        if (self.raw_cube.identity != self.deflated_cube.identity
                or self.raw_cube.trade_ids != self.assignments.trade_ids
                or self.raw_cube.trade_ids != self.deflated_cube.trade_ids
                or self.raw_cube.dates != self.deflated_cube.dates
                or set(self.profiles) != set(self.assignments.netting_sets)
                or set(self.deflated_profiles) != set(self.profiles)):
            raise ValueError("native exposure result must bind the same path and netting axes")
        for name in ("profiles", "deflated_profiles"):
            values = dict(getattr(self, name))
            if any(value.identity != self.raw_cube.identity or value.dates != self.raw_cube.dates
                   for value in values.values()):
                raise ValueError("profiles must bind the exposure scenario")
            object.__setattr__(self, name, MappingProxyType(values))


@dataclass(frozen=True, slots=True)
class NativeXvaResult:
    """Static uncollateralized CVA and DVA, endpoint integration on the effective grid."""
    by_netting_set: Mapping[str, XvaResult]
    integration: str = "deflated_right_endpoint_survival_decrements"

    def __post_init__(self):
        values = dict(self.by_netting_set)
        if (not values or any(not isinstance(row, XvaResult)
                or not isfinite(row.cva) or not isfinite(row.dva)
                or row.cva < 0 or row.dva < 0 for row in values.values())):
            raise ValueError("one typed XVA result per netting set required")
        object.__setattr__(self, "by_netting_set", MappingProxyType(values))

    @property
    def cva(self):
        return sum(row.cva for row in self.by_netting_set.values())

    @property
    def dva(self):
        return sum(row.dva for row in self.by_netting_set.values())


__all__ = ["NativeScenarioConfiguration", "NativeNettingCredit", "NativeCreditConfiguration",
           "NativeSensitivityConfiguration", "NativeExposureResult", "NativeXvaResult"]
