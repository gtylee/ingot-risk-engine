"""ORE exposure/XVA report construction for source-validated netting sets.

The adapters own source/configuration validation and the economic inputs. This
module only consumes typed, once-deflated profiles, stored cube values, credit
curves, independently resolved trade/netting maturities and any additional
computed adjustments required by the source.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.exposure.kernels import (
    CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments,
    cva_dva_endpoint_values, compute_cva_dva,
)
from ingot.exposure.marginal_allocation import marginal_exposures
from ingot.reports.exposure import (
    rows_from_deflated_profile, render_netting_exposure, render_trade_exposure,
    native_float_exposure_profile,
)
from ingot.reports.xva import TRADE_ABSENT, XVA_FIELDS, XvaRow, render_xva


_CREDIT_FIELDS = frozenset(("CVA", "DVA"))
# Funding amounts can be source-computed even when nominal XML flags are off.
# The adapter must pass the effective active set and the actual computed values.
_SUPPORTED_ADJUSTMENTS = _CREDIT_FIELDS | frozenset((
    "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP",
    "COLVA", "CollateralFloor",
))


def _freeze_map(values):
    return MappingProxyType(dict(values))


@dataclass(frozen=True, slots=True)
class NativeInactiveCsaXvaReportInputs:
    """Complete native-format inputs for exposure, XVA and native allocation.

    The active adjustments are the effective source calculation set, not merely
    nominal XML flags. For CVA/DVA, we can compute the native credit integration
    from the float-stored exposure profile and supplied credit curves. Funding
    and any explicitly supplied numeric adjustments must come from the caller's
    calculation (not inferred from missing output). Expected collateral can be
    supplied for active CSA agreements. Native no-allocation trade allocations
    are zero; collateral/KVA remain absent for trade rows.
    """

    discounted_cube: DiscountedMarkCube
    assignments: NettingAssignments
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    netting_maturities: Mapping[str, date]
    trade_maturities: Mapping[str, date]
    discount_factors: tuple[float, ...]
    discount_reference: str
    credit_by_netting_set: Mapping[str, CreditInputs]
    active_adjustments: tuple[str, ...] = ("CVA",)
    computed_adjustments_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    computed_adjustments_by_trade: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    expected_collateral_by_netting_set: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    allocation_method: str = "None"
    allocated_exposures_by_trade: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]] = field(default_factory=dict)
    active_exposure_by_netting_set: Mapping[str, object] = field(default_factory=dict)
    marginal_allocation_limit: float = 100000.0
    double_precision: bool = False

    def __post_init__(self):
        cube = self.discounted_cube
        if (not isinstance(cube, DiscountedMarkCube)
                or not isinstance(self.assignments, NettingAssignments)
                or cube.trade_ids != self.assignments.trade_ids):
            raise ValueError("native XVA requires stored trade cube and matching netting assignments")
        marks = cube.values.array
        if (type(self.double_precision) is not bool
                or (self.double_precision and (
                    marks.dtype != np.float64 or self.active_exposure_by_netting_set
                    or self.expected_collateral_by_netting_set or self.allocation_method != "None"))
                or (not self.double_precision and any(
                    not np.array_equal(trade, trade.astype(np.float32)) for trade in marks))
                or not np.all(marks[:, :, 0] == marks[:, :1, 0])):
            raise ValueError("native XVA requires selected cube precision and path-independent t0")
        sets = set(self.assignments.netting_sets)
        trades = set(cube.trade_ids)
        for label, expected, profiles, maturities in (
            ("netting", sets, self.profiles_by_netting_set, self.netting_maturities),
            ("trade", trades, self.profiles_by_trade, self.trade_maturities),
        ):
            if set(profiles) != expected or set(maturities) != expected:
                raise ValueError(f"native XVA {label} identities must match the stored cube")
            for key, profile in profiles.items():
                if (not isinstance(profile, DeflatedExposureProfiles)
                        or profile.identity != cube.identity or profile.dates != cube.dates):
                    raise ValueError(f"native XVA {label} profile {key!r} does not match the cube identity")
            if any(not isinstance(v, date) or v < cube.dates[0] for v in maturities.values()):
                raise ValueError(f"native XVA {label} maturities must be resolved calendar dates")
        factors = tuple(float(x) for x in self.discount_factors)
        if (not self.discount_reference or len(factors) != len(cube.dates)
                or any(not isfinite(x) or x <= 0 for x in factors)):
            raise ValueError("native XVA discount factors must cover each date")
        active = tuple(self.active_adjustments)
        if not active or len(set(active)) != len(active) or set(active) - _SUPPORTED_ADJUSTMENTS:
            raise ValueError("unsupported or duplicated native inactive-CSA adjustments")
        if set(self.credit_by_netting_set) != sets or any(
            not isinstance(credit, CreditInputs) or credit.dates != cube.dates
            or credit.clock_id != cube.clock_id for credit in self.credit_by_netting_set.values()
        ):
            raise ValueError("native XVA credit inputs must match each netting set and cube dates")
        allocated = {key: (tuple(float(v) for v in pair[0]), tuple(float(v) for v in pair[1]))
                     for key, pair in self.allocated_exposures_by_trade.items()}
        if (self.allocation_method not in {"None", "Marginal"}
                or (self.allocation_method == "Marginal" and set(allocated) not in (set(), trades))
                or (self.allocation_method == "None" and allocated)
                or any(len(epe) != len(cube.dates) or len(ene) != len(cube.dates)
                       or not np.isfinite(epe).all() or not np.isfinite(ene).all()
                       for epe, ene in allocated.values())):
            raise ValueError("native XVA marginal allocations must match every trade and date")
        active_exposure = dict(self.active_exposure_by_netting_set)
        if (set(active_exposure) - sets
                or (self.allocation_method == "Marginal"
                    and (not isfinite(self.marginal_allocation_limit) or self.marginal_allocation_limit <= 0))):
            raise ValueError("native XVA active collateral allocation inputs are invalid")
        for label, expected, computed in (
            ("netting", sets, self.computed_adjustments_by_netting_set),
            ("trade", trades, self.computed_adjustments_by_trade),
        ):
            if set(computed) - expected:
                raise ValueError(f"native XVA computed {label} adjustments have unknown identities")
            for key in expected:
                values = dict(computed.get(key, {}))
                optional = {"COLVA", "CollateralFloor"} if label == "trade" else set()
                if (set(values) - set(active)
                        or set(active) - _CREDIT_FIELDS - set(values) - optional
                        or any(isinstance(v, bool) or not isfinite(v) for v in values.values())):
                    raise ValueError(f"missing or invalid computed {label} adjustments for {key!r}")
        for attr in ("profiles_by_netting_set", "profiles_by_trade", "netting_maturities",
                     "trade_maturities", "credit_by_netting_set"):
            object.__setattr__(self, attr, _freeze_map(getattr(self, attr)))
        for attr in ("computed_adjustments_by_netting_set", "computed_adjustments_by_trade"):
            object.__setattr__(self, attr, _freeze_map(
                {k: _freeze_map(v) for k, v in getattr(self, attr).items()}))
        collateral = {key: tuple(float(v) for v in values)
                      for key, values in self.expected_collateral_by_netting_set.items()}
        if (set(collateral) - sets or any(len(values) != len(cube.dates)
                or any(not isfinite(v) for v in values) for values in collateral.values())):
            raise ValueError("native XVA expected collateral must match known netting sets and dates")
        object.__setattr__(self, "expected_collateral_by_netting_set", _freeze_map(collateral))
        object.__setattr__(self, "allocated_exposures_by_trade", _freeze_map(allocated))
        object.__setattr__(self, "active_exposure_by_netting_set", _freeze_map(active_exposure))
        object.__setattr__(self, "discount_factors", factors)
        object.__setattr__(self, "active_adjustments", active)


def render_native_inactive_csa_xva_reports(
    inputs: NativeInactiveCsaXvaReportInputs, *, netting_profiles: bool = True,
    trade_profiles: bool = True,
) -> Mapping[str, str]:
    """Select exposure CSVs without changing XVA or its Basel calculations."""
    if not isinstance(inputs, NativeInactiveCsaXvaReportInputs):
        raise TypeError("typed native inactive-CSA XVA inputs required")
    cube, assignments = inputs.discounted_cube, inputs.assignments
    dates, currency = cube.dates, cube.currency
    asof, horizon = dates[0], dates[-1]
    output = {}
    xva_rows = []
    trade_to_net = dict(zip(assignments.trade_ids, assignments.netting_sets, strict=True))
    allocated = dict(inputs.allocated_exposures_by_trade)
    if inputs.allocation_method == "Marginal":
        values = np.asarray(cube.values.array, dtype=np.float32)
        for net in sorted(inputs.profiles_by_netting_set):
            indices = [i for i, label in enumerate(assignments.netting_sets) if label == net]
            default = np.asarray(values[indices], dtype=float).sum(axis=0)
            active = inputs.active_exposure_by_netting_set.get(net)
            if active is None:
                signed = default
                balance = np.zeros_like(default)
                balance[:, 0] = default[:, 0]
            else:
                signed = np.column_stack((default[:, 0], np.asarray(active.stored_exposure, dtype=float).T))
                balance = np.column_stack((default[:, 0], np.asarray(active.settled_collateral, dtype=float).T))
            positive, negative = marginal_exposures(
                values[indices], signed, balance, limit=inputs.marginal_allocation_limit)
            for local, index in enumerate(indices):
                allocated[cube.trade_ids[index]] = (
                    tuple(float(value) for value in positive[local]),
                    tuple(float(value) for value in negative[local]))

    def rows_and_xva(key, net, profile, maturity, *, netting):
        expected = None
        if netting:
            expected = inputs.expected_collateral_by_netting_set.get(net)
            if expected is None:
                # The native inactive-CSA net row retains its initial net mark
                # as expected collateral. Trade rows never consume this sum.
                t0 = sum(float(cube.values[i][0][0])
                         for i, value in enumerate(assignments.netting_sets) if value == net)
                expected = (t0, *((0.0,) * (len(dates) - 1)))
        rows, basel = rows_from_deflated_profile(
            profile, discount_factors=inputs.discount_factors,
            discount_reference=inputs.discount_reference,
            contract_maturity=maturity, key=key, netting=netting,
            expected_collateral=expected,
        )
        published = profile if inputs.double_precision else native_float_exposure_profile(profile)
        rendered_rows = tuple(replace(
            row, values=dict(row.values, EPE=published.epe[i], ENE=published.ene[i],
                             **({} if netting else {
                                 "AllocatedEPE": allocated[key][0][i]
                                 if inputs.allocation_method == "Marginal" else 0.0,
                                 "AllocatedENE": allocated[key][1][i]
                                 if inputs.allocation_method == "Marginal" else 0.0,
                             }))) for i, row in enumerate(rows))
        credit = compute_cva_dva(published, inputs.credit_by_netting_set[net])
        values = {field: (None if not netting and field in TRADE_ABSENT else 0.0)
                  for field in XVA_FIELDS}
        if "CVA" in inputs.active_adjustments:
            values["CVA"] = credit.cva
        if "DVA" in inputs.active_adjustments:
            values["DVA"] = credit.dva
        supplied = (inputs.computed_adjustments_by_netting_set if netting
                    else inputs.computed_adjustments_by_trade)
        values.update(supplied.get(key, {}))
        if netting:
            allocated_cva, allocated_dva = credit.cva, credit.dva
        elif inputs.allocation_method == "Marginal":
            allocated_epe, allocated_ene = allocated[key]
            allocated_cva, allocated_dva = cva_dva_endpoint_values(
                allocated_epe, allocated_ene, inputs.credit_by_netting_set[net])
        else:
            allocated_cva = allocated_dva = 0.0
        values.update(AllocatedCVA=allocated_cva, AllocatedDVA=allocated_dva,
                      BaselEPE=basel[0], BaselEEPE=basel[1])
        xva_rows.append(XvaRow(None if netting else key, net, currency,
                               inputs.allocation_method, values))
        return rendered_rows

    # Native ReportWriter::writeXVA iterates ordered netting sets and then the
    # ordered portfolio map. Every trade immediately follows its own net row.
    for net in sorted(inputs.profiles_by_netting_set):
        rows = rows_and_xva(net, net, inputs.profiles_by_netting_set[net],
                            inputs.netting_maturities[net], netting=True)
        if netting_profiles:
            output[f"exposure_nettingset_{net}.csv"] = render_netting_exposure(
                asof, horizon, currency, rows)
        for trade in sorted(key for key in cube.trade_ids if trade_to_net[key] == net):
            rows = rows_and_xva(trade, net, inputs.profiles_by_trade[trade],
                                inputs.trade_maturities[trade], netting=False)
            if trade_profiles:
                output[f"exposure_trade_{trade}.csv"] = render_trade_exposure(
                    asof, horizon, currency, rows)
    output["xva.csv"] = render_xva(currency, xva_rows)
    return _freeze_map(output)


__all__ = ["NativeInactiveCsaXvaReportInputs", "render_native_inactive_csa_xva_reports"]
