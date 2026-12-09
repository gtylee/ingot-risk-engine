"""Immutable live-only artifacts for incremental deterministic pricing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.cashflows.native_swap_pricing import PreparedNativeSwapGeometry
from ingot.domain.analytics_request import ValuationSettings
from ingot.domain.analytics_results import NativeCashflowValuation
from ingot.domain.context import ValuationContext
from ingot.market.fx_spot import FxSpotQuote
from ingot.products.bond_terms import BondContract, BondPrice


@dataclass(frozen=True, slots=True)
class BondDependencyGeometry:
    """Exact historical coupon dependencies; bond price still owns compilation."""

    contract: BondContract
    asof: date
    include_settlement_date_flows: bool
    required_fixings: tuple[tuple[str, date], ...]


@dataclass(frozen=True, slots=True)
class LocalPricingKey:
    """Only sources actually read by the scoped deterministic product kernel."""

    trade_id: str
    product_type: str
    economic_terms: tuple
    asof: date
    settings: ValuationSettings | None
    index_registry_identity: str | None
    curve_roles: tuple[tuple[str, str, str], ...]
    fixing_values: tuple[tuple[str, date, float | None], ...]
    product_inputs: tuple = ()


@dataclass(frozen=True, slots=True)
class FxLocalLegValue:
    """Signed local currency payment PV, prior to explicit reporting conversion."""

    currency: str
    payment_date: date
    signed_amount: float
    discount_factor: float
    signed_npv: float
    discount_source_identity: str
    settled: bool


@dataclass(frozen=True, slots=True)
class LocalTradePricing:
    """Actual native local valuation, retaining its typed detailed outputs."""

    trade_id: str
    product_type: str
    currency: str | None
    npv: float | None
    cashflows: tuple[NativeCashflowValuation, ...] = ()
    bond_value: BondPrice | None = None
    fx_legs: tuple[FxLocalLegValue, ...] = ()

    def __post_init__(self):
        if self.product_type == "FXForward":
            if self.currency is not None or self.npv is not None or len(self.fx_legs) != 2:
                raise ValueError("FX local value requires two separately discounted currency legs")
        elif (self.product_type not in {"Swap", "Bond"} or self.currency is None
              or self.npv is None or not isfinite(self.npv) or self.fx_legs):
            raise ValueError("native local value requires a finite single-currency price")
        if (self.product_type == "Bond") != (self.bond_value is not None):
            raise ValueError("bond local price details must be retained")
        if any(row.trade_id != self.trade_id for row in self.cashflows):
            raise ValueError("native local cashflow ownership differs from trade")


@dataclass(frozen=True, slots=True)
class ReportingPricingKey:
    """FX-only changes never require another local QuantLib valuation."""

    reporting_currency: str
    spots: tuple[FxSpotQuote, ...]


@dataclass(frozen=True, slots=True)
class DeterministicTradeValue:
    local: LocalTradePricing
    currency: str
    npv: float
    spots: tuple[FxSpotQuote, ...]

    def __post_init__(self):
        if not isfinite(self.npv):
            raise ValueError("reporting NPV must be finite")

    @property
    def trade_id(self) -> str:
        return self.local.trade_id

    @property
    def local_npv(self) -> float | None:
        return self.local.npv

    @property
    def product_type(self) -> str:
        return self.local.product_type

    @property
    def cashflows(self) -> tuple[NativeCashflowValuation, ...]:
        return self.local.cashflows


@dataclass(frozen=True, slots=True)
class TradePricingEntry:
    local_key: LocalPricingKey
    geometry: PreparedNativeSwapGeometry | BondDependencyGeometry | None
    reporting_key: ReportingPricingKey
    value: DeterministicTradeValue

    @property
    def local(self) -> LocalTradePricing:
        return self.value.local


@dataclass(frozen=True, slots=True)
class DeterministicPricingState:
    """Only current portfolio entries; no retained generations or live QL objects."""

    context: ValuationContext
    ordered_trade_ids: tuple[str, ...]
    entries: Mapping[str, TradePricingEntry]
    geometry_compiled_trade_ids: tuple[str, ...]
    geometry_reused_trade_ids: tuple[str, ...]
    repriced_trade_ids: tuple[str, ...]
    reporting_recomputed_trade_ids: tuple[str, ...]
    reused_trade_ids: tuple[str, ...]
    deleted_trade_ids: tuple[str, ...]

    def __post_init__(self):
        ids = tuple(self.ordered_trade_ids)
        entries = dict(self.entries)
        if (len(ids) != len(set(ids)) or set(ids) != set(entries)
                or any(not isinstance(entry, TradePricingEntry)
                       or entry.local_key.trade_id != key or entry.value.trade_id != key
                       or entry.value.currency != self.context.base_currency
                       for key, entry in entries.items())):
            raise ValueError("deterministic pricing state has inconsistent live trade identities")
        if (set(self.reused_trade_ids) & set(self.reporting_recomputed_trade_ids)
                or set(self.reused_trade_ids) | set(self.reporting_recomputed_trade_ids) != set(ids)
                or not set(self.repriced_trade_ids) <= set(self.reporting_recomputed_trade_ids)
                or set(self.deleted_trade_ids) & set(ids)):
            raise ValueError("deterministic pricing work counts must partition current values")
        object.__setattr__(self, "ordered_trade_ids", ids)
        object.__setattr__(self, "entries", MappingProxyType({key: entries[key] for key in ids}))

    @property
    def npvs(self) -> Mapping[str, float]:
        return MappingProxyType({key: self.entries[key].value.npv for key in self.ordered_trade_ids})

    @property
    def total_npv(self) -> float:
        # Preserve the existing canonical portfolio addition order, including
        # reproducible rounding around offsetting trades.
        return sum(self.entries[key].value.npv for key in self.ordered_trade_ids)

    @property
    def cashflows(self) -> tuple[NativeCashflowValuation, ...]:
        return tuple(row for key in self.ordered_trade_ids for row in self.entries[key].local.cashflows)

    @property
    def bond_values(self) -> tuple[BondPrice, ...]:
        return tuple(self.entries[key].local.bond_value for key in self.ordered_trade_ids
                     if self.entries[key].local.bond_value is not None)

    @property
    def fx_values(self) -> Mapping[str, tuple[FxLocalLegValue, ...]]:
        return MappingProxyType({key: self.entries[key].local.fx_legs for key in self.ordered_trade_ids
                                 if self.entries[key].local.fx_legs})


__all__ = ["BondDependencyGeometry", "DeterministicPricingState", "TradePricingEntry",
           "LocalPricingKey", "ReportingPricingKey", "LocalTradePricing", "FxLocalLegValue",
           "DeterministicTradeValue"]
