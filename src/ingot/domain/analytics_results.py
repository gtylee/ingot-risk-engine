"""Typed public result contracts for native Python analytics."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.domain.validation import _text
from ingot.market.native_product_inputs import NativeProductMarketInputs
from ingot.market.native_inputs import DatedCurve
from ingot.conventions.registry import IndexConventionRegistry
from ingot.market.native_recipe_types import NativeCurveCalibration
from ingot.products.bond_terms import BondPrice
from ingot.products.inflation_bond_terms import InflationBondPrice
from ingot.products.mbs_terms import MbsPrice
from ingot.products.bond_forward_terms import BondForwardPrice
from ingot.products.bond_repo_terms import BondRepoPrice
from ingot.products.callable_bond_terms import CallableBondPrice
from ingot.products.convertible_bond import ConvertibleBondPrice
from ingot.products.equity_option import EquityOptionPrice
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.arithmetic import SensitivityResult
from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class NativeCashflowValuation:
    trade_id: str
    leg_number: int
    cashflow_number: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    signed_amount: float
    signed_accrued_amount: float
    signed_npv: float
    coupon_rate: float
    accrual_fraction: float
    currency: str
    fixing_date: date | None
    fixing_value: float | None
    fixing_source: str
    settled: bool
    flow_type: str
    discount_source_identity: str
    forward_source_identity: str

    def __post_init__(self) -> None:
        from ingot.domain.validation import _currency, _date, _finite, _text
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        object.__setattr__(self, "currency", _currency(self.currency, "cashflow currency"))
        for name in ("leg_number", "cashflow_number"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("accrual_start", "accrual_end", "payment_date"):
            _date(getattr(self, name), name)
        if self.accrual_end < self.accrual_start:
            raise ValueError("cashflow accrual dates must be ordered")
        for name in ("signed_amount", "signed_accrued_amount", "signed_npv",
                     "coupon_rate", "accrual_fraction"):
            _finite(getattr(self, name), name)
        if self.fixing_date is not None:
            _date(self.fixing_date, "fixing_date")
        if self.fixing_value is not None:
            _finite(self.fixing_value, "fixing_value")
        for name in ("fixing_source", "flow_type", "discount_source_identity",
                     "forward_source_identity"):
            object.__setattr__(self, name, _text(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class NativeTradeValuation:
    trade_id: str
    currency: str
    npv: float
    product_type: str = "Swap"

    def __post_init__(self) -> None:
        from ingot.domain.validation import _currency, _text
        object.__setattr__(self, "trade_id", _text(self.trade_id, "trade_id"))
        object.__setattr__(self, "currency", _currency(self.currency, "valuation currency"))
        if isinstance(self.npv, bool) or not isinstance(self.npv, (int, float)) or not isfinite(self.npv):
            raise ValueError("trade NPV must be finite")
        if self.product_type not in {"Swap", "Bond", "EquityOption", "CallableBond", "ConvertibleBond", "InflationBond", "MBS",
                                    "BondForward", "BondRepo"}:
            raise ValueError("native valuation must declare its supported product type")


@dataclass(frozen=True, slots=True)
class NativePricingResult:
    context: ValuationContext
    trades: tuple[NativeTradeValuation, ...]
    cashflows: tuple[NativeCashflowValuation, ...]
    bonds: tuple[BondPrice, ...] = ()
    equity_options: tuple[EquityOptionPrice, ...] = ()
    callable_bonds: tuple[CallableBondPrice, ...] = ()
    convertible_bonds: tuple[ConvertibleBondPrice, ...] = ()
    inflation_bonds: tuple[InflationBondPrice, ...] = ()
    mbs_pools: tuple[MbsPrice, ...] = ()
    bond_forwards: tuple[BondForwardPrice, ...] = ()
    bond_repos: tuple[BondRepoPrice, ...] = ()

    def __post_init__(self) -> None:
        trades, flows = tuple(self.trades), tuple(self.cashflows)
        if not isinstance(self.context, ValuationContext):
            raise TypeError("native pricing result requires ValuationContext")
        if any(not isinstance(row, NativeTradeValuation) for row in trades):
            raise TypeError("native trade results must contain NativeTradeValuation values")
        if any(not isinstance(row, NativeCashflowValuation) for row in flows):
            raise TypeError("native cashflow results must contain NativeCashflowValuation values")
        if (len({row.trade_id for row in trades}) != len(trades)
                or not {row.trade_id for row in flows} <= {row.trade_id for row in trades}):
            raise ValueError("native result trade identities are inconsistent")
        object.__setattr__(self, "trades", trades)
        object.__setattr__(self, "cashflows", flows)
        for name, cls, kind, npv_field in (
            ("bonds", BondPrice, "Bond", "signed_npv"),
            ("equity_options", EquityOptionPrice, "EquityOption", "npv"),
            ("callable_bonds", CallableBondPrice, "CallableBond", "signed_npv"),
            ("convertible_bonds", ConvertibleBondPrice, "ConvertibleBond", "signed_npv"),
            ("inflation_bonds", InflationBondPrice, "InflationBond", "signed_npv"),
            ("mbs_pools", MbsPrice, "MBS", "signed_npv"),
            ("bond_forwards", BondForwardPrice, "BondForward", "signed_npv"),
            ("bond_repos", BondRepoPrice, "BondRepo", "signed_npv"),
        ):
            details = tuple(getattr(self, name))
            if any(not isinstance(row, cls) or (name == "bonds" and isinstance(row, InflationBondPrice))
                   for row in details):
                raise TypeError(f"native {name} detail records must be typed")
            expected = {row.trade_id: (row.npv, row.currency) for row in trades if row.product_type == kind}
            actual = {row.trade_id: (getattr(row, npv_field), row.currency) for row in details}
            if actual != expected or len(actual) != len(details):
                raise ValueError(f"native {name} details do not match the trade valuations")
            object.__setattr__(self, name, details)
        swap_ids = {trade.trade_id for trade in trades if trade.product_type == "Swap"}
        if any(row.trade_id not in swap_ids for row in flows):
            raise ValueError("native swap coupon rows cannot represent other product cashflows")

    @property
    def npvs(self) -> Mapping[str, float]:
        return MappingProxyType({trade.trade_id: trade.npv for trade in self.trades})


@dataclass(frozen=True, slots=True)
class MarketResult:
    configuration_id: str
    curve_identities: tuple[tuple[str, str], ...]
    discount_roles: tuple[tuple[str, str], ...]
    projection_roles: tuple[tuple[str, str], ...]
    provenance: str
    built_curves: tuple[DatedCurve, ...] = ()
    curve_calibrations: tuple[NativeCurveCalibration, ...] = ()
    product_market: NativeProductMarketInputs = NativeProductMarketInputs()
    index_conventions: IndexConventionRegistry = field(default_factory=IndexConventionRegistry, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "configuration_id", _text(self.configuration_id, "configuration_id"))
        object.__setattr__(self, "provenance", _text(self.provenance, "market provenance"))
        for name in ("curve_identities", "discount_roles", "projection_roles"):
            object.__setattr__(self, name, tuple(tuple(item) for item in getattr(self, name)))
        for name in ("built_curves", "curve_calibrations"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not isinstance(self.index_conventions, IndexConventionRegistry):
            raise TypeError("typed index convention registry required")
        if not isinstance(self.product_market, NativeProductMarketInputs):
            raise TypeError("typed native product market result required")
        identities = dict(self.curve_identities)
        if (self.built_curves and
                (any(not isinstance(curve, DatedCurve) for curve in self.built_curves)
                 or len(self.built_curves) != len(identities)
                 or set(identities) != {curve.curve_id for curve in self.built_curves})):
            raise ValueError("native built curve identities must agree")
        if any(not isinstance(item, NativeCurveCalibration)
               or identities.get(item.curve_id) != item.source_identity
               for item in self.curve_calibrations):
            raise ValueError("native curve calibration evidence differs from the resolved market")


    @property
    def inflation_curve_identities(self) -> tuple[tuple[str, str], ...]:
        """Supplied CPI inventory lives beside, not inside, nominal curve roles."""
        return tuple(sorted((curve.curve_id, curve.source_identity)
                            for curve in self.product_market.inflation_curves))


@dataclass(frozen=True, slots=True)
class AnalyticsResult:
    pricing: NativePricingResult | None
    market: MarketResult
    simulation: ScenarioPaths | None = None
    exposure: NativeExposureResult | None = None
    xva: NativeXvaResult | None = None
    sensitivity: SensitivityResult[RiskFactorKey] | None = None


__all__ = ["AnalyticsResult", "MarketResult", "NativeCashflowValuation", "NativePricingResult", "NativeTradeValuation"]
