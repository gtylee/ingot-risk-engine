"""Typed results for source-configured deterministic CurveBuilding prices."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ingot.cashflows.ore_swap import DatedSwapCouponValue
from ingot.reports.ore_npv import OreNpvReportRow

PRICED = "PRICED"
DUPLICATE_ID = "DUPLICATE_ID"
DEFERRED_SWAP = "DEFERRED_SWAP"
UNSUPPORTED_PRODUCT = "UNSUPPORTED_PRODUCT"


class CurveBuildingPortfolioError(ValueError):
    """A raw portfolio request cannot be resolved without assumptions."""


@dataclass(frozen=True, slots=True)
class CurveBuildingTradeStatus:
    ordinal: int
    trade_id: str
    trade_type: str
    status: str
    reason: str
    duplicate_of_ordinal: int | None = None

    def __post_init__(self) -> None:
        if (self.ordinal < 1 or not self.trade_id or not self.trade_type
                or self.status not in {PRICED, DUPLICATE_ID, DEFERRED_SWAP, UNSUPPORTED_PRODUCT}
                or (self.status == DUPLICATE_ID) != (self.duplicate_of_ordinal is not None)):
            raise ValueError("invalid CurveBuilding portfolio trade disposition")


@dataclass(frozen=True, slots=True)
class CurveBuildingFraValuation:
    trade_id: str
    index_name: str
    fixing_date: date
    fixing_value: float
    strike: float
    accrual_start: date
    accrual_end: date
    accrual_fraction: float
    signed_settlement_amount: float
    discount_factor: float
    fx_rate_local_to_base: float
    report_row: OreNpvReportRow

    def __post_init__(self) -> None:
        numbers = (
            self.fixing_value, self.strike, self.accrual_fraction, self.signed_settlement_amount,
            self.discount_factor, self.fx_rate_local_to_base,
        )
        if (not self.trade_id or not self.index_name or self.accrual_fraction <= 0
                or self.discount_factor <= 0 or self.fx_rate_local_to_base <= 0
                or any(not isfinite(float(value)) for value in numbers)
                or self.report_row.trade_id != self.trade_id):
            raise ValueError("invalid source-bound FRA valuation")


@dataclass(frozen=True, slots=True)
class CurveBuildingSwapValuation:
    trade_id: str
    currency: str
    coupons: tuple[DatedSwapCouponValue, ...]
    fx_rate_local_to_base: float
    report_row: OreNpvReportRow

    def __post_init__(self) -> None:
        coupons = tuple(self.coupons)
        numbers = (self.fx_rate_local_to_base,)
        if (not self.trade_id or len(self.currency) != 3 or not self.currency.isalpha()
                or not coupons or any(row.trade_id != self.trade_id for row in coupons)
                or any(row.currency != self.currency for row in coupons)
                or self.fx_rate_local_to_base <= 0
                or any(not isfinite(float(value)) for value in numbers)
                or self.report_row.trade_id != self.trade_id
                or self.report_row.trade_type != "Swap"
                or self.report_row.npv_currency != self.currency):
            raise ValueError("invalid source-bound Swap valuation")
        object.__setattr__(self, "coupons", coupons)


@dataclass(frozen=True, slots=True)
class CurveBuildingPortfolioResult:
    source_entrypoint: Path
    asof: date
    base_currency: str
    source_sha256: Mapping[str, str]
    trade_statuses: tuple[CurveBuildingTradeStatus, ...]
    fra_valuations: tuple[CurveBuildingFraValuation, ...]
    swap_valuations: tuple[CurveBuildingSwapValuation, ...]
    active_analytics: tuple[str, ...]
    active_output_files: Mapping[str, str]
    report_blockers: tuple[str, ...]
    npv_excerpt: str

    def __post_init__(self) -> None:
        hashes = dict(self.source_sha256)
        if (not self.source_entrypoint.is_absolute()
                or len(self.base_currency) != 3 or not self.base_currency.isalpha()
                or not hashes
                or any(len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value)
                       for value in hashes.values())
                or len({row.ordinal for row in self.trade_statuses}) != len(self.trade_statuses)
                or len({row.trade_id for row in self.fra_valuations}) != len(self.fra_valuations)
                or len({row.trade_id for row in self.swap_valuations}) != len(self.swap_valuations)):
            raise ValueError("incomplete CurveBuilding portfolio result")
        valuations = (*self.fra_valuations, *self.swap_valuations)
        if len({row.trade_id for row in valuations}) != len(valuations):
            raise ValueError("a portfolio trade cannot have multiple deterministic valuations")
        priced_ids = {row.trade_id for row in self.trade_statuses if row.status == PRICED}
        if priced_ids != {row.trade_id for row in valuations}:
            raise ValueError("priced portfolio identities and valuations differ")
        output_files = dict(self.active_output_files)
        if (set(output_files) != set(self.active_analytics)
                or len(set(output_files.values())) != len(output_files)
                or any(not value or Path(value).is_absolute() or ".." in Path(value).parts
                       for value in output_files.values())):
            raise ValueError("active ORE report output names are incomplete or unsafe")
        object.__setattr__(self, "source_sha256", MappingProxyType(hashes))
        object.__setattr__(self, "trade_statuses", tuple(self.trade_statuses))
        object.__setattr__(self, "fra_valuations", tuple(self.fra_valuations))
        object.__setattr__(self, "swap_valuations", tuple(self.swap_valuations))
        object.__setattr__(self, "active_analytics", tuple(self.active_analytics))
        object.__setattr__(self, "active_output_files", MappingProxyType(output_files))
        object.__setattr__(self, "report_blockers", tuple(self.report_blockers))

    @property
    def source_trade_count(self) -> int:
        return len(self.trade_statuses)

    @property
    def priced_trade_count(self) -> int:
        return len(self.fra_valuations) + len(self.swap_valuations)

    @property
    def duplicate_trade_ids(self) -> tuple[str, ...]:
        return tuple(row.trade_id for row in self.trade_statuses
                     if row.status == DUPLICATE_ID)

    @property
    def complete_npv_report_available(self) -> bool:
        return all(row.status == PRICED for row in self.trade_statuses)
