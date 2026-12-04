"""Per-path fixing state transitions for lifecycle replay."""
from __future__ import annotations

from datetime import date
from types import MappingProxyType
from typing import Mapping

from ingot.lifecycle.types import (
    FixingKey,
    FixingRecord,
    FixingStatus,
    LifecyclePlan,
)


def initial_fixings(plan: LifecyclePlan) -> Mapping[FixingKey, FixingRecord]:
    """Return immutable history and as-of projections for a fresh path."""
    values: dict[FixingKey, FixingRecord] = {
        key: FixingRecord(value, FixingStatus.HISTORICAL, key.fixing_date, "historical input")
        for key, value in plan.historical_fixings.items()
    }
    values.update({
        key: FixingRecord(value, FixingStatus.PROJECTED, plan.asof, "asof projection")
        for key, value in plan.projected_fixings.items()
        if key not in values
    })
    return MappingProxyType(values)


def update_projections(records: Mapping[FixingKey, FixingRecord],
                       projections: Mapping[FixingKey, float],
                       observed_on: date) -> Mapping[FixingKey, FixingRecord]:
    """Refresh un-fixed projections while preserving every historical or locked value."""
    updated = dict(records)
    for key, value in projections.items():
        previous = updated.get(key)
        if previous is None or previous.status == FixingStatus.PROJECTED:
            updated[key] = FixingRecord(value, FixingStatus.PROJECTED, observed_on, "path projection")
    return MappingProxyType(updated)


def lock_fixing(value: float, observed_on: date, *, source: str = "path observation") -> FixingRecord:
    """Create the immutable realized record used after its fixing event."""
    return FixingRecord(value, FixingStatus.LOCKED, observed_on, source)


__all__ = ["initial_fixings", "lock_fixing", "update_projections"]
