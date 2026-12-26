"""Shared request types for typed engine capability dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ingot.reports.ore_request import OreReportRequest

if TYPE_CHECKING:
    from ingot.adapters.minimal_setup_request import MinimalSetupRequest


class EngineCapabilityStatus(StrEnum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    RESOLVED = "RESOLVED"
    INVALID_SUPPORTED = "INVALID_SUPPORTED"


@dataclass(frozen=True, slots=True)
class EngineCapabilityDispatch:
    """One capability decision with a shared parsed report request."""

    capability: str
    status: EngineCapabilityStatus
    request: MinimalSetupRequest | None = None
    error: str | None = None
    prepared_result: object | None = None
    report_request: OreReportRequest | None = None

    @classmethod
    def from_original_cli_bundle(
        cls, capability: str, prepared_result: object, report_request: OreReportRequest,
    ) -> EngineCapabilityDispatch:
        """Resolve a bounded original-CLI bundle, refusing incomplete CPI pricing."""
        if capability == "zero_coupon_cpi_deterministic" and not getattr(prepared_result, "complete", False):
            error = getattr(prepared_result, "error", None) or getattr(prepared_result, "diagnostic", "")
            return cls(capability, EngineCapabilityStatus.INVALID_SUPPORTED, error=error)
        return cls("original_cli_reports", EngineCapabilityStatus.RESOLVED,
                   prepared_result=prepared_result, report_request=report_request)
