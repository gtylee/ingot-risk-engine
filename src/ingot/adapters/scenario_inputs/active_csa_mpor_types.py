"""Identity-checked source types for active CSA MPOR results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.exposure.kernels import CreditInputs, NettingAssignments, XvaResult
from ingot.exposure.ore_credit import OreStaticCredit


@dataclass(frozen=True, slots=True)
class ActiveCsaMporNettingResult:
    """One netting set's source-style collateralized profile and credit result."""

    netting_set_id: str
    exposure: OreSymmetricDefaultExposure
    credit: CreditInputs
    adjustments: XvaResult
    native_credit: OreStaticCredit | None = None

    def __post_init__(self) -> None:
        if (not self.netting_set_id
                or self.exposure.netting_set != self.netting_set_id
                or self.credit.dates != self.exposure.profiles.dates
                or self.credit.clock_id != self.exposure.profiles.clock_id
                or not isinstance(self.adjustments, XvaResult)
                or (self.native_credit is not None and (
                    self.native_credit.profile is not self.exposure.profiles
                    or self.native_credit.credit != self.credit or self.native_credit.double_precision
                    or self.native_credit.adjustment != self.adjustments))):
            raise ValueError("active-CSA MPOR result must share one netting, date and scenario identity")


@dataclass(frozen=True, slots=True)
class ActiveCsaMporSourceRun:
    """Source-bound collateralized valuation for one active mixed-product net."""

    result: ActiveCsaMporNettingResult
    assignments: NettingAssignments
    counterparty: str
    own_obligor: str | None
    maturity: date
    source_sha256: tuple[tuple[str, str], ...]
    csa_sha256: str
    credit_provenance: str

    def __post_init__(self) -> None:
        if (self.result.netting_set_id not in self.assignments.netting_sets
                or not self.counterparty
                or self.counterparty == self.own_obligor
                or self.maturity < self.result.exposure.profiles.dates[0]
                or len(self.csa_sha256) != 64 or not self.credit_provenance
                or not self.source_sha256):
            raise ValueError("source active-CSA result must retain its selected legal and input lineage")

__all__ = ["ActiveCsaMporNettingResult", "ActiveCsaMporSourceRun"]
