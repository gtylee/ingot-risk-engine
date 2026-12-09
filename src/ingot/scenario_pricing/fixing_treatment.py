"""Shared valuation-date fixing policy for source and native API paths."""
from enum import Enum


class AsOfFixingTreatment(Enum):
    """Distinguish explicit API t0 fixing resolution from ORE monthly updates."""

    RESOLVED_AT_T0 = "resolved_at_t0"
    NATIVE_EXACT_EVENT = "native_exact_event"
    ORE_UPDATE_INTERVAL = "ore_update_interval"
