"""Static credit calculated at ORE's exposure-cube storage precision.

ORE's ExposureCalculator and NettedExposureCalculator store the aggregated
EPE/ENE endpoint in a float (or double) cube. StaticCreditXvaCalculator reads
that stored endpoint, not a CSV-rounded amount or the wider Basel profile.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.exposure.kernels import (
    CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube,
    NettingAssignments, XvaResult, cva_dva_endpoint_values,
)
from ingot.exposure.marginal_allocation import marginal_exposures


@dataclass(frozen=True, slots=True)
class OreStoredExposure:
    epe: tuple[float, ...]
    ene: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class OreStaticCredit:
    profile: DeflatedExposureProfiles
    stored: OreStoredExposure
    credit: CreditInputs
    adjustment: XvaResult
    double_precision: bool


def ore_exposure_storage(profile: DeflatedExposureProfiles, *,
                         double_precision: bool = False) -> OreStoredExposure:
    """Retain the independent PFE/Basel basis; narrow only EPE and ENE."""
    if not isinstance(profile, DeflatedExposureProfiles) or type(double_precision) is not bool:
        raise TypeError("ORE exposure storage requires a deflated profile and cube precision")
    if double_precision:
        return OreStoredExposure(profile.epe, profile.ene)

    def store(values):
        with np.errstate(over="ignore"):
            stored = np.asarray(values, dtype=np.float32)
        if not np.isfinite(stored).all():
            raise ValueError("stored EPE/ENE must be finite at ORE float precision")
        return tuple(stored.tolist())

    return OreStoredExposure(store(profile.epe), store(profile.ene))


def calculate_ore_static_credit(profile: DeflatedExposureProfiles, credit: CreditInputs,
                                *, double_precision: bool = False) -> OreStaticCredit:
    """Integrate the stored EPE/ENE on the original grid, with no extra discount."""
    stored = ore_exposure_storage(profile, double_precision=double_precision)
    if profile.dates != credit.dates or profile.clock_id != credit.clock_id:
        raise ValueError("exposure and credit date/clock grids must match")
    return OreStaticCredit(profile, stored, credit,
                           XvaResult(*cva_dva_endpoint_values(stored.epe, stored.ene, credit)),
                           double_precision)


@dataclass(frozen=True, slots=True)
class OreAllocatedCredit:
    epe: tuple[float, ...]
    ene: tuple[float, ...]
    adjustment: XvaResult


@dataclass(frozen=True, slots=True)
class OreStaticCreditBook:
    netting: Mapping[str, OreStaticCredit]
    trades: Mapping[str, OreStaticCredit]
    allocated_trades: Mapping[str, OreAllocatedCredit]
    double_precision: bool


def calculate_ore_static_credit_book(
    cube: DiscountedMarkCube, assignments: NettingAssignments,
    netting_profiles: Mapping[str, DeflatedExposureProfiles],
    trade_profiles: Mapping[str, DeflatedExposureProfiles],
    credit_by_netting_set: Mapping[str, CreditInputs], *,
    double_precision: bool = False, allocation_method: str = "None",
    marginal_limit: float = 100000.0,
    active_exposure_by_netting_set: Mapping[str, object] | None = None,
    netting_credit: Mapping[str, OreStaticCredit] | None = None,
) -> OreStaticCreditBook:
    """Resolve native report credit before handing it to the serializers."""
    nets, trades = set(assignments.netting_sets), set(cube.trade_ids)
    active = active_exposure_by_netting_set or {}
    if (cube.trade_ids != assignments.trade_ids or set(netting_profiles) != nets
            or set(trade_profiles) != trades
            or set(credit_by_netting_set) != nets
            or any(not isinstance(c, CreditInputs) or c.dates != cube.dates
                   or c.clock_id != cube.clock_id for c in credit_by_netting_set.values())):
        raise ValueError("native XVA credit inputs must match each netting set, trade and cube dates")
    if (type(double_precision) is not bool or allocation_method not in {"None", "Marginal"}
            or set(active) - nets or (double_precision and (active or allocation_method != "None"))):
        raise ValueError("native XVA allocation inputs are incompatible with selected cube precision")
    existing = netting_credit or {}
    if set(existing) - nets or any(
        not isinstance(result, OreStaticCredit) or result.profile is not netting_profiles[key]
        or result.credit != credit_by_netting_set[key] or result.double_precision != double_precision
        for key, result in existing.items()
    ):
        raise ValueError("precalculated native net credit differs from the bound profile, curve or precision")
    netting_credit = {
        key: (existing[key] if key in existing else calculate_ore_static_credit(
            profile, credit_by_netting_set[key], double_precision=double_precision))
        for key, profile in netting_profiles.items()
    }

    trade_credit = {
        key: calculate_ore_static_credit(trade_profiles[key], credit_by_netting_set[net],
                                         double_precision=double_precision)
        for key, net in zip(assignments.trade_ids, assignments.netting_sets, strict=True)
    }
    allocated = {}
    if allocation_method == "Marginal":
        values = np.asarray(cube.values.array, dtype=np.float32)
        for net in sorted(nets):
            indices = [i for i, name in enumerate(assignments.netting_sets) if name == net]
            default = np.asarray(values[indices], dtype=float).sum(axis=0)
            ex = active.get(net)
            if ex is None:
                signed = default
                balance = np.zeros_like(default)
                balance[:, 0] = default[:, 0]
            else:
                signed_dates = getattr(ex, "stored_exposure_array", None)
                settled_dates = getattr(ex, "settled_collateral_array", None)
                if signed_dates is None:
                    signed_dates = np.asarray(ex.stored_exposure, dtype=float)
                if settled_dates is None:
                    settled_dates = np.asarray(ex.settled_collateral, dtype=float)
                signed = np.column_stack((default[:, 0], signed_dates.T))
                balance = np.column_stack((default[:, 0], settled_dates.T))
            positive, negative = marginal_exposures(values[indices], signed, balance, limit=marginal_limit)
            for local, index in enumerate(indices):
                epe = tuple(float(value) for value in positive[local])
                ene = tuple(float(value) for value in negative[local])
                # The marginal kernel already stores allocated EPE/ENE as
                # float32; integrate those signed endpoints without a recast.
                allocated[cube.trade_ids[index]] = OreAllocatedCredit(
                    epe, ene, XvaResult(*cva_dva_endpoint_values(epe, ene, credit_by_netting_set[net])))
    return OreStaticCreditBook(MappingProxyType(netting_credit), MappingProxyType(trade_credit),
                               MappingProxyType(allocated), double_precision)
