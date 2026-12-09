"""Immutable result contracts for the shared mixed-asset scenario source."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

import numpy as np

from ingot.domain.mixed_bond_analytics import BondExposureAttribution
from ingot.domain.mixed_bond_lineage import (
    validate_mixed_exposure_receipt, validate_combined_marks, signed_sleeve_marks,
)
from ingot.domain.financing_exposure import (
    CrossProductNettingAttestation, FinancingExposureAttribution,
    validate_financing_netting_attestations, validate_retained_security_lots,
)
from ingot.domain.financing_lineage import RepoMarkReceipt, validate_financing_mark_receipts
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeExposureResult, NativeXvaResult
from ingot.domain.validation import _text
from ingot.exposure.array_storage import Float64Array
from ingot.exposure.kernels import TradeMarkCube
from ingot.exposure.native import CounterpartyMarkAssignment
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.paths import ScenarioPaths

if TYPE_CHECKING:
    from ingot.scenario_pricing.lgm_bond_forward_paths import ForwardRealisedPayoff


@dataclass(frozen=True, slots=True, kw_only=True)
class HoldingSleeveDistribution:
    """Signed reporting-currency value distribution, never positive exposure/PFE."""

    sleeve_id: str
    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    signed_marks: Float64Array  # [path,date], no deflation and no positive-part clipping
    mean: tuple[float, ...]
    q05: tuple[float, ...]
    median: tuple[float, ...]
    q95: tuple[float, ...]
    quantile_method: str = "linear_signed_quantiles"

    def __post_init__(self):
        object.__setattr__(self, "sleeve_id", _text(self.sleeve_id, "sleeve ID"))
        ids, dates = tuple(self.trade_ids), tuple(self.dates)
        if (not ids or len(ids) != len(set(ids)) or not dates
                or dates[0] != self.identity.clock_reference_date
                or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("sleeve distribution requires unique holdings and ordered dates")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        marks = Float64Array.from_values(self.signed_marks, (len(self.identity.path_ids), len(dates)),
                                        name="signed sleeve marks")
        object.__setattr__(self, "signed_marks", marks)
        for name in ("mean", "q05", "median", "q95"):
            row = tuple(float(value) for value in getattr(self, name))
            if len(row) != len(dates) or not np.isfinite(row).all():
                raise ValueError("sleeve distribution must have finite signed date statistics")
            object.__setattr__(self, name, row)
        if any(not a <= b <= c for a, b, c in zip(self.q05, self.median, self.q95)):
            raise ValueError("signed sleeve quantiles must be ordered")

    @property
    def currency(self) -> str:
        return self.identity.base_currency


@dataclass(frozen=True, slots=True, kw_only=True)
class MixedAssetLgmResult:
    """Ordinary derivative XVA, signed holdings and separately labelled envelope validation."""

    paths: ScenarioPaths
    derivative_exposure: NativeExposureResult | None
    derivative_xva: NativeXvaResult | None
    derivative_assignments: tuple[CounterpartyMarkAssignment, ...]
    derivative_credit: NativeCreditConfiguration | None
    bond_marks: TradeMarkCube | None
    bond_attributions: tuple[BondExposureAttribution, ...]
    holding_sleeves: Mapping[str, HoldingSleeveDistribution]
    envelope_exposure: NativeExposureResult | None = None
    envelope_xva: NativeXvaResult | None = None
    envelope_assignments: tuple[CounterpartyMarkAssignment, ...] = ()
    envelope_credit: NativeCreditConfiguration | None = None
    contractual_exposure: NativeExposureResult | None = None
    contractual_xva: NativeXvaResult | None = None
    contractual_assignments: tuple[CounterpartyMarkAssignment, ...] = ()
    contractual_credit: NativeCreditConfiguration | None = None
    financing_marks: TradeMarkCube | None = None
    financing_attributions: tuple[FinancingExposureAttribution, ...] = ()
    cross_product_netting_attestations: tuple[CrossProductNettingAttestation, ...] = ()
    forward_payoff_receipts: Mapping[str, ForwardRealisedPayoff] = field(default_factory=dict)
    forward_payoff_receipt_digests: Mapping[str, str] = field(default_factory=dict)
    repo_mark_receipts: Mapping[str, RepoMarkReceipt] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.paths, ScenarioPaths):
            raise TypeError("shared native LGM scenario paths are required")
        derivatives = tuple(self.derivative_assignments)
        envelope = tuple(self.envelope_assignments)
        contractual = tuple(self.contractual_assignments)
        finance = tuple(self.financing_attributions)
        object.__setattr__(self, "contractual_assignments", contractual)
        object.__setattr__(self, "financing_attributions", finance)
        object.__setattr__(self, "derivative_assignments", derivatives)
        object.__setattr__(self, "envelope_assignments", envelope)
        for exposure, xva, assignments, credit in (
                (self.derivative_exposure, self.derivative_xva, derivatives, self.derivative_credit),
                (self.contractual_exposure, self.contractual_xva, contractual, self.contractual_credit),
                (self.envelope_exposure, self.envelope_xva, envelope, self.envelope_credit)):
            validate_mixed_exposure_receipt(paths=self.paths, exposure=exposure, xva=xva,
                assignments=assignments, credit=credit)
        attrs = tuple(self.bond_attributions)
        if any(not isinstance(row, BondExposureAttribution) for row in attrs):
            raise TypeError("typed bond exposure attributions are required")
        bond_ids = tuple(row.trade_id for row in attrs)
        forward, digests, repo = validate_financing_mark_receipts(paths=self.paths,
            financing_marks=self.financing_marks, attributions=finance,
            forward_receipts=self.forward_payoff_receipts,
            forward_receipt_digests=self.forward_payoff_receipt_digests, repo_receipts=self.repo_mark_receipts)
        object.__setattr__(self, "forward_payoff_receipts", forward)
        object.__setattr__(self, "forward_payoff_receipt_digests", digests)
        object.__setattr__(self, "repo_mark_receipts", repo)
        validate_retained_security_lots(bond_attributions=attrs, financing_attributions=finance)
        attestations = validate_financing_netting_attestations(derivative_assignments=derivatives,
            financing_attributions=finance, attestations=self.cross_product_netting_attestations)
        object.__setattr__(self, "cross_product_netting_attestations", attestations)
        derivative_cube = self.derivative_exposure.raw_cube if self.derivative_exposure else None
        if bool(finance) != (self.contractual_exposure is not None):
            raise ValueError("contractual combined exposure requires explicit financing attributions")
        if finance:
            expected = {row.trade_id: row for row in derivatives} | {
                row.trade_id: row.assignment for row in finance}
            if {row.trade_id: row for row in contractual} != expected:
                raise ValueError("contractual counterparty/netting assignments differ from actual attribution")
            if self.derivative_credit is not None:
                rows = {row.netting_set: row for row in self.contractual_credit.netting_sets}
                if any(rows[row.netting_set] != row for row in self.derivative_credit.netting_sets):
                    raise ValueError("contractual credit must preserve selected derivative net credit exactly")
            validate_combined_marks(combined_cube=self.contractual_exposure.raw_cube,
                retained_cubes=((derivative_cube, None), (self.financing_marks, None)),
                label="contractual")
        if bool(bond_ids) != (self.bond_marks is not None):
            raise ValueError("bond marks must match explicit attributions")
        if self.bond_marks is not None and (self.bond_marks.trade_ids != bond_ids
                or self.bond_marks.identity != self.paths.identity
                or self.bond_marks.dates != self.paths.grid.calendar_dates):
            raise ValueError("bond marks must bind the attributed holdings and shared scenario")
        sleeves = dict(self.holding_sleeves)
        sleeve_ids = {row.sleeve_id for row in attrs if row.purpose == "holding_sleeve"}
        if set(sleeves) != sleeve_ids or any(
                key != row.sleeve_id or row.identity != self.paths.identity
                or row.dates != self.paths.grid.calendar_dates
                or row.trade_ids != tuple(a.trade_id for a in attrs if a.sleeve_id == key)
                for key, row in sleeves.items()):
            raise ValueError("signed sleeves must bind their attributed holdings and shared scenario")
        for sleeve in sleeves.values():
            if not np.array_equal(sleeve.signed_marks.array,
                                  signed_sleeve_marks(bond_cube=self.bond_marks,
                                                      trade_ids=sleeve.trade_ids)):
                raise ValueError("signed sleeve marks differ from the attributed raw holding marks")
        envelope_bonds = {row.trade_id: CounterpartyMarkAssignment(trade_id=row.trade_id,
            netting_set=row.netting_set, counterparty=row.counterparty)
            for row in attrs if row.purpose == "ore_envelope_validation"}
        envelope_ids = set(envelope_bonds)
        ordinary_ids = {row.trade_id for row in derivatives}
        finance_ids = {row.trade_id for row in finance}
        if ordinary_ids.intersection(finance_ids):
            raise ValueError("financing obligations cannot appear in ordinary derivative-only exposure")
        if (ordinary_ids | finance_ids).intersection(bond_ids):
            raise ValueError("ordinary derivative XVA cannot include holdings")
        if bool(envelope_ids) != (self.envelope_exposure is not None):
            raise ValueError("source-envelope validation requires explicit envelope holdings")
        if self.envelope_exposure:
            combined = contractual if finance else derivatives
            expected = {row.trade_id: row for row in combined} | envelope_bonds
            if {row.trade_id: row for row in envelope} != expected:
                raise ValueError("source-envelope counterparty/netting assignments differ from explicit bond or derivative attribution")
            ordinary_cube = self.contractual_exposure.raw_cube if finance else derivative_cube
            validate_combined_marks(combined_cube=self.envelope_exposure.raw_cube,
                retained_cubes=((ordinary_cube, None), (self.bond_marks, envelope_ids)),
                label="source-envelope")
        object.__setattr__(self, "bond_attributions", attrs)
        object.__setattr__(self, "holding_sleeves", MappingProxyType(sleeves))

    @property
    def contractual_scope(self) -> str | None:
        return ("explicit_uncollateralized_contractual_netting_selected_financing_mark_bases"
                if self.contractual_exposure is not None else None)

    @property
    def envelope_scope(self) -> str | None:
        return ("ore_source_envelope_validation_not_contractual_counterparty_xva"
                if self.envelope_exposure is not None else None)
