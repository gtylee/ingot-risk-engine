"""Identity-checked source data for CCS XVA report construction."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import NativeMporFlowDepths
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS, require_requested_adjustments_computed,
)
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, DeflatedExposureProfiles, NettingAssignments,
    TradeMarkCube, XvaResult,
)
from ingot.exposure.ore_credit import OreStaticCredit

_RUN_SCOPE = "source_ccs_lgm_native_schema_active_or_inactive"


@dataclass(frozen=True, slots=True)
class ExposureCCSXvaRun:
    """Configured CCS/local swap paths with shared raw/deflated exposure and credit results."""

    entrypoint: Path
    market_run: ExposureCCSLgmRun
    trade_book: ExposureSwapPortfolio
    ordinary_pricing_t0_npv_base: Mapping[str, float]
    scenario_market_cube_t0_npv_base: Mapping[str, float]
    max_t0_ordinary_vs_cube_base: float
    raw_marks: ExposureLinearPortfolioMarks
    raw_cube: TradeMarkCube
    discounted_cube: DiscountedMarkCube
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    assignments: NettingAssignments
    credit_by_netting_set: Mapping[str, CreditInputs]
    native_credit_by_netting_set: Mapping[str, OreStaticCredit]
    counterparty_by_netting_set: Mapping[str, str]
    netting_maturities: Mapping[str, date]
    base_currency_discount_factors: tuple[float, ...]
    base_currency_discount_reference: str
    source_sha256: tuple[tuple[str, str], ...]
    credit_provenance: str
    requested_adjustments: tuple[str, ...]
    active_exposure_by_netting_set: Mapping[str, OreSymmetricDefaultExposure] = field(default_factory=dict)
    active_collateral_adjustments_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    computed_adjustments: tuple[str, ...] = ("CVA",)
    funding_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    funding_by_trade: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    scope: str = _RUN_SCOPE
    mpor_flow_depths: NativeMporFlowDepths | None = None
    mpor_collateral_side_reports: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mpor_flow_depths is not None:
            self.mpor_flow_depths.bind(self.discounted_cube)
        elif self.mpor_collateral_side_reports:
            raise ValueError("MPOR collateral companion reports require source-owned flow depths")
        object.__setattr__(self, "mpor_collateral_side_reports",
                           MappingProxyType(dict(self.mpor_collateral_side_reports)))
        profiles = dict(self.profiles_by_netting_set)
        trade_profiles = dict(self.profiles_by_trade)
        hashes = tuple(sorted(tuple(item) for item in self.source_sha256))
        identity = self.market_run.generated_paths.scenarios.identity
        ids = self.trade_book.trade_ids
        ordinary_t0 = {str(name): float(value)
                       for name, value in self.ordinary_pricing_t0_npv_base.items()}
        cube_t0 = {str(name): float(value)
                   for name, value in self.scenario_market_cube_t0_npv_base.items()}
        if (self.scope != _RUN_SCOPE or not ids or len(set(ids)) != len(ids)
                or set(ordinary_t0) != set(ids) or set(cube_t0) != set(ids)
                or not np.isfinite(tuple(ordinary_t0.values())).all()
                or not np.isfinite(tuple(cube_t0.values())).all()
                or not np.isfinite(self.max_t0_ordinary_vs_cube_base)
                or self.max_t0_ordinary_vs_cube_base < 0.0
                or not isinstance(self.raw_marks, ExposureLinearPortfolioMarks)
                or self.raw_marks.identity != identity
                or self.raw_marks.model_spec_fingerprint != self.market_run.pricing_market.paths.model_spec_fingerprint
                or dict(self.raw_marks.maturity_by_trade) != dict(self.trade_book.maturities)
                or self.raw_marks.dates != self.raw_cube.dates
                or set(self.raw_marks) != set(ids)
                or self.raw_cube.trade_ids != ids
                or self.discounted_cube.trade_ids != ids
                or self.raw_cube.dates != self.discounted_cube.dates
                or self.raw_cube.identity != identity or self.discounted_cube.identity != identity
                or self.assignments.trade_ids != ids
                or tuple(self.assignments.netting_sets) != tuple(self.trade_book.bindings[t][1] for t in ids)
                or set(profiles) != set(self.assignments.netting_sets)
                or set(trade_profiles) != set(ids)
                or set(profiles) != set(self.credit_by_netting_set)
                or set(profiles) != set(self.native_credit_by_netting_set)
                or set(profiles) != set(self.counterparty_by_netting_set)
                or set(profiles) != set(self.netting_maturities)
                or {(n, cp) for n, cp in self.counterparty_by_netting_set.items()}
                    != {(n, cp) for cp, n in self.trade_book.bindings.values()}
                or not self.credit_provenance or not hashes
                or len({name for name, _ in hashes}) != len(hashes)
                or any(len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)
                       for _, digest in hashes)
                or not self.requested_adjustments
                or not self.base_currency_discount_reference):
            raise ValueError("CCS XVA result must retain complete source/path/netting identity")
        require_requested_adjustments_computed(self.requested_adjustments, self.computed_adjustments)
        for value in (*profiles.values(), *trade_profiles.values()):
            if (not isinstance(value, DeflatedExposureProfiles)
                    or value.identity != identity or value.dates != self.raw_cube.dates
                    or value.currency != self.raw_cube.currency
                    or value.path_ids != self.raw_cube.path_ids):
                raise ValueError("CCS report profiles must retain the raw generated path and date axes")
        if (any(cube_t0[trade] != float(self.raw_cube.marks[index][0][0])
                for index, trade in enumerate(ids))
                or max((abs(ordinary_t0[trade] - cube_t0[trade]) for trade in ids),
                       default=0.0) != self.max_t0_ordinary_vs_cube_base):
            raise ValueError("ordinary pricing and scenario-market cube T0 values were conflated")
        discounts = tuple(float(value) for value in self.base_currency_discount_factors)
        if (len(discounts) != len(self.raw_cube.dates)
                or any(not np.isfinite(value) or value <= 0 for value in discounts)):
            raise ValueError("CCS report discount factors must match the exact exposure date grid")
        for net, credit in self.credit_by_netting_set.items():
            if credit.provenance != self.credit_provenance or credit.dates != self.raw_cube.dates:
                raise ValueError("CCS credit must retain the selected source provenance and date grid")
            expected = max(self.trade_book.maturities[t] for t, ns in zip(ids,self.assignments.netting_sets) if ns == net)
            if self.netting_maturities[net] != expected:
                raise ValueError("CCS netting maturity must follow the assigned trades")
            result = self.native_credit_by_netting_set[net]
            if (not isinstance(result, OreStaticCredit) or result.profile is not profiles[net]
                    or result.credit != credit or result.double_precision):
                raise ValueError("CCS native credit differs from its bound profile, curve or precision")
        if not set(self.active_exposure_by_netting_set) <= set(profiles):
            raise ValueError("active exposure must belong to a source netting set")
        collateral_adjustments = {net: MappingProxyType(dict(values)) for net, values in
                                  self.active_collateral_adjustments_by_netting_set.items()}
        if (set(collateral_adjustments) != set(self.active_exposure_by_netting_set)
                or any(set(values) != {"COLVA", "CollateralFloor"}
                       or any(not np.isfinite(value) for value in values.values())
                       for values in collateral_adjustments.values())):
            if self.active_exposure_by_netting_set or collateral_adjustments:
                raise ValueError("active CSA adjustment identities differ from selected agreements")
        funding_net = {key: dict(value) for key, value in self.funding_by_netting_set.items()}
        funding_trade = {key: dict(value) for key, value in self.funding_by_trade.items()}
        if (set(funding_net) != set(profiles) or set(funding_trade) != set(ids)
                or any(set(values) - set(FUNDING_FIELDS)
                       or any(not np.isfinite(value) for value in values.values())
                       for values in (*funding_net.values(), *funding_trade.values()))):
            raise ValueError("CCS funding rows must match each source net and trade")
        for net, active in self.active_exposure_by_netting_set.items():
            if active.profiles != profiles[net]:
                raise ValueError("active collateral profile differs from reported exposure")
        object.__setattr__(self, "active_exposure_by_netting_set", MappingProxyType(dict(self.active_exposure_by_netting_set)))
        object.__setattr__(self, "active_collateral_adjustments_by_netting_set",
                           MappingProxyType(collateral_adjustments))
        for name in ("credit_by_netting_set", "native_credit_by_netting_set",
                     "counterparty_by_netting_set", "netting_maturities"):
            object.__setattr__(self,name,MappingProxyType(dict(getattr(self,name))))
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "profiles_by_netting_set", MappingProxyType(profiles))
        object.__setattr__(self, "profiles_by_trade", MappingProxyType(trade_profiles))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "ordinary_pricing_t0_npv_base", MappingProxyType(ordinary_t0))
        object.__setattr__(self, "scenario_market_cube_t0_npv_base", MappingProxyType(cube_t0))
        object.__setattr__(self, "requested_adjustments", tuple(self.requested_adjustments))
        object.__setattr__(self, "computed_adjustments", tuple(self.computed_adjustments))
        object.__setattr__(self, "funding_by_netting_set", MappingProxyType({
            key: MappingProxyType(value) for key, value in funding_net.items()}))
        object.__setattr__(self, "funding_by_trade", MappingProxyType({
            key: MappingProxyType(value) for key, value in funding_trade.items()}))
        object.__setattr__(self, "base_currency_discount_factors", discounts)

    @property
    def adjustments_by_netting_set(self) -> Mapping[str, XvaResult]:
        """Credit at the same endpoint precision used by native reports."""
        return MappingProxyType({net: value.adjustment
                                 for net, value in self.native_credit_by_netting_set.items()})


__all__ = ["ExposureCCSXvaRun"]
