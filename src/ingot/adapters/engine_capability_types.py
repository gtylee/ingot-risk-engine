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
