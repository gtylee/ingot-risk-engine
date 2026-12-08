"""Typed today-market rows contributed by source product report adapters."""
from __future__ import annotations

from dataclasses import dataclass

from ingot.reports.ore_npv import OreNpvReportRow
from ingot.reports.ore_cashflow import OreCashflowReportRow


@dataclass(frozen=True, slots=True)
class ExposureOrdinaryRows:
    npv: tuple[OreNpvReportRow, ...]
    cashflows: tuple[OreCashflowReportRow, ...]

    def __post_init__(self):
        ids = tuple(row.trade_id for row in self.npv)
        if (not ids or len(ids) != len(set(ids))
                or any(not isinstance(row,OreNpvReportRow) for row in self.npv)
                or any(not isinstance(row,OreCashflowReportRow) for row in self.cashflows)
                or {row.trade_id for row in self.cashflows} != set(ids)):
            raise ValueError("ordinary product rows must cover exactly the selected active trade identities")
