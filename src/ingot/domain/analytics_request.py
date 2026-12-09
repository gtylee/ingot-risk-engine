"""Typed public request contracts for native Python analytics."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ingot.domain.context import ValuationContext
from ingot.domain.trades import CapFloorTrade, FXForward, Swap, Trade
from ingot.domain.equity_option import EquityOptionContract
from ingot.domain.native_analytics import (
    NativeScenarioConfiguration, NativeCreditConfiguration, NativeSensitivityConfiguration,
)
from ingot.domain.validation import _text
from ingot.market.native_product_inputs import NativeProductMarketInputs
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.products.bond_terms import BondContract
from ingot.products.inflation_bond_terms import InflationBondContract
from ingot.products.mbs_terms import MbsPoolContract
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.products.callable_bond_terms import CallableBondContract
from ingot.products.convertible_terms import ConvertibleBondContract
from ingot.conventions.daycounts import day_counter
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor
from ingot.simulation.lgm import LGMParams


@dataclass(frozen=True, slots=True)
class ValuationSettings:
    today_fixing: str = "historical"
    include_settlement_date_flows: bool = False
    use_at_par_coupons_curves: bool = False
    use_at_par_coupons_trades: bool = False

    def __post_init__(self) -> None:
        if self.today_fixing not in {"historical", "projected"}:
            raise ValueError("today_fixing must be historical or projected")
        for field in ("include_settlement_date_flows", "use_at_par_coupons_curves",
                      "use_at_par_coupons_trades"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be bool")


@dataclass(frozen=True, slots=True)
class Portfolio:
    trades: tuple[Trade | BondContract | EquityOptionContract | CallableBondContract | ConvertibleBondContract
                  | InflationBondContract | MbsPoolContract | BondForwardContract | BondRepoContract, ...]

    def __post_init__(self) -> None:
        trades = tuple(self.trades)
        if not trades or any(not isinstance(trade, (
                Swap, FXForward, CapFloorTrade, BondContract, EquityOptionContract,
                CallableBondContract, ConvertibleBondContract, InflationBondContract, MbsPoolContract,
                BondForwardContract, BondRepoContract))
                for trade in trades):
            raise ValueError("portfolio requires one or more typed INGOT trades")
        ids = tuple(trade.trade_id for trade in trades)
        if len(ids) != len(set(ids)):
            raise ValueError("portfolio trade IDs must be unique")
        object.__setattr__(self, "trades", trades)


@dataclass(frozen=True, slots=True)
class ModelConfiguration:
    """Explicit ordered rate/FX model factors and curve/clock bindings."""

    rate_parameters: Mapping[str, LGMParams]
    model_discount_curves: Mapping[str, str]
    currencies: tuple[str, ...]
    fx_factors: tuple[FxLgmFactor, ...]
    correlation: tuple[tuple[float, ...], ...]
    measure_currency: str
    process_clock: str

    def __post_init__(self) -> None:
        parameters = {str(key).upper(): value for key, value in self.rate_parameters.items()}
        curves = {str(key).upper(): _text(value, "model discount curve ID")
                  for key, value in self.model_discount_curves.items()}
        currencies = tuple(str(value).upper() for value in self.currencies)
        factors = tuple(self.fx_factors)
        if (len(parameters) != len(self.rate_parameters)
                or len(curves) != len(self.model_discount_curves)
                or not parameters or set(parameters) != set(curves)
                or set(parameters) != set(currencies)):
            raise ValueError("each explicit model currency requires one model discount curve")
        if any(not isinstance(value, LGMParams) for value in parameters.values()):
            raise TypeError("rate_parameters must contain LGMParams")
        if any(value.model_reference_date is None or value.model_day_counter is None
               for value in parameters.values()):
            raise ValueError("model parameters require explicit reference dates and clocks")
        from ingot.domain.validation import _currency
        object.__setattr__(self, "rate_parameters", MappingProxyType(parameters))
        object.__setattr__(self, "model_discount_curves", MappingProxyType(curves))
        object.__setattr__(self, "currencies", currencies)
        object.__setattr__(self, "fx_factors", factors)
        object.__setattr__(self, "correlation", tuple(tuple(row) for row in self.correlation))
        object.__setattr__(self, "measure_currency",
                           _currency(self.measure_currency, "measure currency"))
        object.__setattr__(self, "process_clock", canonical_day_counter(
            _text(self.process_clock, "process clock")))
        # The stochastic process clock and each model curve's own clock
        # need not be the same (as in the ORE DateGrid). Both must be
        # interpretable numerical day counters, not arbitrary labels.
        day_counter(self.process_clock)
        for parameters_for_currency in parameters.values():
            day_counter(parameters_for_currency.model_day_counter)
        CrossAssetLgmSpec(
            self.measure_currency, currencies,
            tuple((currency, parameters[currency]) for currency in currencies),
            (), factors, self.correlation, "LGM", self.process_clock,
        )


@dataclass(frozen=True, slots=True)
class AnalyticsSelection:
    pricing: bool = True
    cashflows: bool = True
    calibration: bool = False
    simulation: bool = False
    exposure: bool = False
    xva: bool = False
    sensitivity: bool = False

    def __post_init__(self) -> None:
        if any(type(getattr(self, name)) is not bool for name in
               ("pricing", "cashflows", "calibration", "simulation", "exposure", "xva", "sensitivity")):
            raise ValueError("analytics selections must be bool")
        if not self.pricing and self.cashflows:
            raise ValueError("cashflow results require pricing")

    @property
    def advanced(self) -> tuple[str, ...]:
        return tuple(name for name in
                     ("calibration", "simulation", "exposure", "xva", "sensitivity")
                     if getattr(self, name))


@dataclass(frozen=True, slots=True)
class AnalyticsRequest:
    context: ValuationContext
    portfolio: Portfolio
    market: MarketInputs
    market_configuration: MarketConfiguration
    settings: ValuationSettings = ValuationSettings()
    model: ModelConfiguration | None = None
    analytics: AnalyticsSelection = AnalyticsSelection()
    scenario: NativeScenarioConfiguration | None = None
    credit: NativeCreditConfiguration | None = None
    risk: NativeSensitivityConfiguration | None = None
    product_market: NativeProductMarketInputs = NativeProductMarketInputs()

    def __post_init__(self) -> None:
        if not isinstance(self.context, ValuationContext):
            raise TypeError("typed ValuationContext required")
        if not isinstance(self.portfolio, Portfolio):
            raise TypeError("typed Portfolio required")
        if not isinstance(self.market, MarketInputs):
            raise TypeError("typed MarketInputs required")
        if not isinstance(self.market_configuration, MarketConfiguration):
            raise TypeError("typed MarketConfiguration required")
        if not isinstance(self.settings, ValuationSettings):
            raise TypeError("typed ValuationSettings required")
        if self.model is not None and not isinstance(self.model, ModelConfiguration):
            raise TypeError("model must be a typed ModelConfiguration")
        if not isinstance(self.analytics, AnalyticsSelection):
            raise TypeError("typed AnalyticsSelection required")
        for name, cls in (
            ("scenario", NativeScenarioConfiguration), ("credit", NativeCreditConfiguration),
            ("risk", NativeSensitivityConfiguration),
        ):
            item = getattr(self, name)
            if item is not None and not isinstance(item, cls):
                raise TypeError(f"{name} requires a typed {cls.__name__}")
        if not isinstance(self.product_market, NativeProductMarketInputs):
            raise TypeError("typed native product market inputs required")
        if self.context.asof != self.market.asof:
            raise ValueError("valuation context and market dates differ")
        for trade in self.portfolio.trades:
            if isinstance(trade, Swap):
                currencies = {leg.currency for leg in trade.legs}
                if currencies != {self.context.base_currency}:
                    raise ValueError("native swap pricing currently requires all legs in reporting currency")
                for leg in trade.legs:
                    if leg.currency not in self.market_configuration.discount_curves:
                        raise ValueError(f"missing discount binding for {leg.currency}")
                    if leg.leg_type == "float" and leg.index not in self.market_configuration.projection_curves:
                        raise ValueError(f"missing projection binding for {leg.index}")
            elif isinstance(trade, (BondContract, EquityOptionContract,
                                    CallableBondContract, ConvertibleBondContract, InflationBondContract, MbsPoolContract,
                                    BondForwardContract, BondRepoContract)):
                if trade.currency != self.context.base_currency:
                    raise ValueError("native bond and equity pricing requires the reporting currency")
                self.product_market.validate_trade(trade, self.market, self.market_configuration)
        curves = {curve.curve_id: curve for curve in self.market.curves}
        for currency, curve_id in self.market_configuration.discount_curves.items():
            if curve_id not in curves or curves[curve_id].currency != currency:
                raise ValueError(f"discount binding for {currency} does not match a supplied curve")
        for index, curve_id in self.market_configuration.projection_curves.items():
            if curve_id not in curves or not index.startswith(curves[curve_id].currency + "-"):
                raise ValueError(f"projection binding for {index} does not match a supplied curve")
        if self.model is not None:
            if self.model.measure_currency != self.context.base_currency:
                raise ValueError("model measure currency must match the valuation base currency")
            for currency, curve_id in self.model.model_discount_curves.items():
                if curve_id not in curves or curves[curve_id].currency != currency:
                    raise ValueError(f"model discount binding for {currency} does not match a supplied curve")
                parameters = self.model.rate_parameters[currency]
                curve = curves[curve_id]
                if parameters.model_reference_date != self.context.asof:
                    raise ValueError(f"model reference date differs for {currency}")
                if (day_counter(parameters.model_day_counter).name()
                        != day_counter(curve.day_count).name()):
                    raise ValueError(f"model clock differs from selected model discount curve for {currency}")
                # The raw curve is already checked by MarketInputs, but
                # resolving it also verifies the selected curve is bound to
                # the model reference date and has a numerical source identity.
                if isinstance(curve, DatedCurve):
                    curve.resolve(parameters.model_reference_date)


__all__ = ["AnalyticsRequest", "AnalyticsSelection", "ModelConfiguration", "Portfolio", "ValuationSettings"]
