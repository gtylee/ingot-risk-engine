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
from ingot.domain.trades import SwapLeg
from ingot.domain.validation import _currency, _date, _finite, _text
from ingot.market.fx_spot import FxSpotQuote
from ingot.products.bond_terms import BondContract, BondPrice


@dataclass(frozen=True, slots=True)
class BondDependencyGeometry:
    """Exact historical coupon dependencies; bond price still owns compilation."""

    contract: BondContract
    asof: date
    include_settlement_date_flows: bool
    required_fixings: tuple[tuple[str, date], ...]

    def __post_init__(self):
        if not isinstance(self.contract, BondContract) or type(self.include_settlement_date_flows) is not bool:
            raise TypeError("typed bond dependency geometry required")
        _date(self.asof, "bond dependency asof")
        object.__setattr__(self, "required_fixings", tuple(tuple(key) for key in self.required_fixings))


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

    def __post_init__(self):
        _text(self.trade_id, "local pricing trade ID")
        _date(self.asof, "local pricing asof")
        terms = tuple(self.economic_terms)
        if self.product_type == "Swap":
            valid = bool(terms) and all(isinstance(leg, SwapLeg) for leg in terms)
        elif self.product_type == "Bond":
            valid = len(terms) == 1 and isinstance(terms[0], BondContract)
        else:
            valid = (self.product_type == "FXForward" and len(terms) == 5
                     and type(terms[0]) is date and isinstance(terms[1], str)
                     and isinstance(terms[3], str))
        if (not valid or (self.product_type == "FXForward") != (self.settings is None)
                or self.settings is not None and not isinstance(self.settings, ValuationSettings)):
            raise ValueError("typed deterministic product economics and pricing settings required")
        roles = tuple(tuple(row) for row in self.curve_roles)
        fixings = tuple(tuple(row) for row in self.fixing_values)
        if (not roles or len({row[0] for row in roles}) != len(roles)
                or any(len(row) != 3 or any(not isinstance(value, str) or not value for value in row)
                       for row in roles)
                or len({row[:2] for row in fixings}) != len(fixings)
                or any(len(row) != 3 or not isinstance(row[0], str)
                       or type(row[1]) is not date or row[1] > self.asof
                       or row[2] is not None and not isfinite(row[2]) for row in fixings)):
            raise ValueError("local pricing curve/fixing identities are inconsistent")
        object.__setattr__(self, "economic_terms", terms)
        object.__setattr__(self, "curve_roles", roles)
        object.__setattr__(self, "fixing_values", fixings)
        object.__setattr__(self, "product_inputs", tuple(self.product_inputs))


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

    def __post_init__(self):
        object.__setattr__(self, "currency", _currency(self.currency, "FX local leg currency"))
        _date(self.payment_date, "FX local payment date")
        for name in ("signed_amount", "discount_factor", "signed_npv"):
            _finite(getattr(self, name), name)
        _text(self.discount_source_identity, "FX discount source identity")
        if (type(self.settled) is not bool or self.signed_amount == 0.
                or (self.discount_factor != 0. if self.settled else self.discount_factor <= 0.)
                or self.signed_npv != self.signed_amount * self.discount_factor):
            raise ValueError("FX local payment PV must match amount and live discount")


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
        flows, legs = tuple(self.cashflows), tuple(self.fx_legs)
        if self.product_type == "FXForward":
            if (self.currency is not None or self.npv is not None or len(legs) != 2
                    or any(not isinstance(row, FxLocalLegValue) for row in legs)
                    or legs[0].currency == legs[1].currency
                    or legs[0].payment_date != legs[1].payment_date
                    or not legs[0].signed_amount > 0. > legs[1].signed_amount or flows):
                raise ValueError("FX local value requires two separately discounted currency legs")
        elif (self.product_type not in {"Swap", "Bond"} or self.currency is None
              or self.npv is None or not isfinite(self.npv) or legs):
            raise ValueError("native local value requires a finite single-currency price")
        if self.product_type == "Bond":
            if (not isinstance(self.bond_value, BondPrice) or flows
                    or (self.bond_value.trade_id, self.bond_value.currency, self.bond_value.signed_npv)
                    != (self.trade_id, self.currency, self.npv)):
                raise ValueError("bond local price details must match actual native valuation")
        elif self.bond_value is not None:
            raise ValueError("only bonds own bond price details")
        if self.product_type == "Swap" and (
                any(not isinstance(row, NativeCashflowValuation)
                    or (row.trade_id, row.currency) != (self.trade_id, self.currency) for row in flows)
                or self.npv != sum(row.signed_npv for row in flows)):
            raise ValueError("native swap price must reconcile its ordered actual coupon rows")
        object.__setattr__(self, "cashflows", flows)
        object.__setattr__(self, "fx_legs", legs)


@dataclass(frozen=True, slots=True)
class ReportingPricingKey:
    """FX-only changes never require another local QuantLib valuation."""

    reporting_currency: str
    spots: tuple[FxSpotQuote, ...]

    def __post_init__(self):
        base = _currency(self.reporting_currency, "reporting currency")
        spots = tuple(self.spots)
        if any(not isinstance(spot, FxSpotQuote)
               or base not in (spot.base_currency, spot.quote_currency) for spot in spots):
            raise ValueError("reporting FX receipts must be directly oriented to reporting currency")
        if len({(spot.base_currency, spot.quote_currency) for spot in spots}) != len(spots):
            raise ValueError("duplicate reporting spot receipt")
        object.__setattr__(self, "reporting_currency", base)
        object.__setattr__(self, "spots", spots)


@dataclass(frozen=True, slots=True)
class DeterministicTradeValue:
    local: LocalTradePricing
    currency: str
    npv: float
    spots: tuple[FxSpotQuote, ...]

    def __post_init__(self):
        if not isinstance(self.local, LocalTradePricing) or not isfinite(self.npv):
            raise ValueError("typed local price and finite reporting NPV required")
        object.__setattr__(self, "spots", tuple(self.spots))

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

    def __post_init__(self):
        if (not isinstance(self.local_key, LocalPricingKey)
                or not isinstance(self.reporting_key, ReportingPricingKey)
                or not isinstance(self.value, DeterministicTradeValue)
                or (self.local_key.trade_id, self.local_key.product_type)
                != (self.value.trade_id, self.value.product_type)
                or (self.reporting_key.reporting_currency, self.reporting_key.spots)
                != (self.value.currency, self.value.spots)):
            raise ValueError("incremental entry pricing keys differ from actual value")
        kind = self.local_key.product_type
        if kind == "Swap":
            valid = (isinstance(self.geometry, PreparedNativeSwapGeometry)
                     and self.geometry.key.asof == self.local_key.asof
                     and self.geometry.key.index_registry_identity == self.local_key.index_registry_identity)
        elif kind == "Bond":
            valid = (isinstance(self.geometry, BondDependencyGeometry)
                     and self.geometry.asof == self.local_key.asof
                     and self.geometry.contract == self.local_key.economic_terms[0])
        else:
            valid = self.geometry is None
        if not valid:
            raise ValueError("incremental entry geometry differs from its product/asof")

    @property
    def local(self) -> LocalTradePricing:
        return self.value.local


@dataclass(frozen=True, slots=True)
class DeterministicPricingState:
    """Only current portfolio entries; no retained generations or live QL objects."""

    context: ValuationContext
    runtime_identity: str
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
        if not isinstance(self.context, ValuationContext):
            raise TypeError("typed deterministic valuation context required")
        _text(self.runtime_identity, "QuantLib runtime identity")
        for name in ("geometry_compiled_trade_ids", "geometry_reused_trade_ids", "repriced_trade_ids",
                     "reporting_recomputed_trade_ids", "reused_trade_ids", "deleted_trade_ids"):
            values = tuple(getattr(self, name))
            if len(values) != len(set(values)):
                raise ValueError("deterministic work counts cannot contain duplicate trade identities")
            object.__setattr__(self, name, values)
        if (len(ids) != len(set(ids)) or set(ids) != set(entries)
                or any(not isinstance(entry, TradePricingEntry)
                       or entry.local_key.trade_id != key or entry.value.trade_id != key
                       or entry.value.currency != self.context.base_currency
                       or entry.local_key.asof != self.context.asof
                       or isinstance(entry.geometry, PreparedNativeSwapGeometry)
                       and entry.geometry.runtime_identity != self.runtime_identity
                       for key, entry in entries.items())):
            raise ValueError("deterministic pricing state has inconsistent live trade identities")
        if (set(self.geometry_compiled_trade_ids) & set(self.geometry_reused_trade_ids)
                or set(self.geometry_compiled_trade_ids) | set(self.geometry_reused_trade_ids)
                != {key for key, entry in entries.items() if entry.geometry is not None}
                or set(self.reused_trade_ids) & set(self.reporting_recomputed_trade_ids)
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
