"""Immutable identity shared by scenario paths and exposure values.

Path order is part of identity: an array with the same path count but different
path IDs or ordering is not compatible. Run ID, currencies, measure and clock
also travel with values so joins fail closed instead of aligning by shape alone.
"""
from dataclasses import dataclass
from datetime import date, datetime
import re


def canonical_day_counter(value: str) -> str:
    """Normalize common aliases without merging distinct day-count rules."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("day_counter must be a non-empty string")
    token = re.sub(r"\s+", "", value).upper()
    aliases = {
        "ACT/360": "ACT/360",
        "ACTUAL/360": "ACT/360",
        "A360": "ACT/360",
        "ACT360": "ACT/360",
        "ACT/365": "ACT/365F",
        "ACT/365F": "ACT/365F",
        "ACTUAL/365": "ACT/365F",
        "ACTUAL/365(FIXED)": "ACT/365F",
        "ACT/365(FIXED)": "ACT/365F",
        "A365": "ACT/365F",
        "A365F": "ACT/365F",
        "ACT365F": "ACT/365F",
        "30/360(US)": "30/360-US",
        "30/360US": "30/360-US",
    }
    return aliases.get(token, value.strip())


@dataclass(frozen=True, slots=True)
class ScenarioIdentity:
    """Labels one coherent scenario run and its ordered path axis.

    ``base_currency`` labels marks, ``measure_currency`` labels the numeraire,
    and ``day_counter`` names the model clock. Equality therefore acts as a
    strict compatibility check when adapting values between simulation,
    valuation and exposure.
    """
    run_id: str
    base_currency: str
    measure_currency: str
    measure: str
    clock_reference_date: date
    day_counter: str
    path_ids: tuple[int | str, ...]

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("scenario run_id must be non-empty")
        for name in ("base_currency", "measure_currency"):
            value = getattr(self, name).upper()
            if len(value) != 3 or not value.isascii() or not value.isalpha():
                raise ValueError(f"{name} must be a three-letter currency code")
            object.__setattr__(self, name, value)
        if not self.measure.strip() or not self.day_counter.strip():
            raise ValueError("measure and day_counter must be non-empty")
        object.__setattr__(self, "day_counter", canonical_day_counter(self.day_counter))
        if isinstance(self.clock_reference_date, datetime) or not isinstance(self.clock_reference_date, date):
            raise ValueError("clock_reference_date must be a date")
        ids = tuple(self.path_ids)
        if not ids or len(set(ids)) != len(ids) or any(isinstance(i, bool) for i in ids):
            raise ValueError("path_ids must be non-empty and unique")
        if any(not isinstance(i, (int, str)) or (isinstance(i, str) and not i) for i in ids):
            raise ValueError("path_ids must be non-empty strings or integers")
        object.__setattr__(self, "path_ids", ids)
