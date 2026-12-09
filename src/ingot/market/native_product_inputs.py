"""Typed equity and security-specific native market selections.

Curve roles reference the same dated/quote recipe inventory as swap pricing;
no product selection creates or owns a second curve market.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import QuantLib as ql

from ingot.domain.equity_option import EquityOptionContract
from ingot.domain.validation import _text
from ingot.market.equity_option import (
    EquityBlackVolatilityPoint, EquityOptionMarket, EquitySpotQuote,
)
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.market.convertible_bond import ConvertibleBondMarket, IssuerCreditSpreadQuote
from ingot.products.bond_terms import BondContract, BondCreditTerms
from ingot.products.callable_bond_terms import CallableBondContract, CallableBondModel, G2CallableModel, HullWhiteCallableModel
from ingot.products.inflation_bond_terms import InflationBondContract
from ingot.products.mbs_terms import MbsPoolContract
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract
from ingot.market.inflation import InflationCurve
from ingot.products.convertible_terms import ConvertibleBondContract


@dataclass(frozen=True, slots=True)
class NativeEquityMarketSelection:
    """One underlying's selected spot, exact volatility points and curve IDs."""
    configuration_id: str
    spot: EquitySpotQuote
    volatility_points: tuple[EquityBlackVolatilityPoint, ...]
    discount_curve_id: str
    dividend_curve_id: str
    provenance: str
    forecast_curve_id: str | None = None

    def __post_init__(self):
        for name in ("configuration_id", "discount_curve_id", "dividend_curve_id", "provenance"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if self.forecast_curve_id is not None:
            object.__setattr__(self, "forecast_curve_id", _text(self.forecast_curve_id, "equity forecast curve ID"))
        if self.discount_curve_id == self.dividend_curve_id or self.forecast_curve_id == self.dividend_curve_id:
            raise ValueError("equity funding and dividend curve IDs must be distinct")
        if not isinstance(self.spot, EquitySpotQuote):
            raise TypeError("typed selected equity spot is required")
        points = tuple(self.volatility_points)
        if not points or any(not isinstance(point, EquityBlackVolatilityPoint) for point in points):
            raise TypeError("explicit equity Black volatility points are required")
        if (len({(point.expiry, point.strike) for point in points}) != len(points)
                or len({point.quote_id for point in points}) != len(points)
                or any(point.quote_id == self.spot.quote_id for point in points)):
            raise ValueError("equity volatility point identities must be unambiguous")
        if any((point.underlying_id, point.currency, point.asof) !=
               (self.spot.underlying_id, self.spot.currency, self.spot.asof) for point in points):
            raise ValueError("equity spot and volatility identities must agree")
        object.__setattr__(self, "volatility_points", points)

    def volatility_for(self, contract: EquityOptionContract) -> EquityBlackVolatilityPoint:
        if (contract.currency, contract.underlying_id) != (self.spot.currency, self.spot.underlying_id):
            raise ValueError("equity market selection does not match option identity")
        matches = [point for point in self.volatility_points
                   if (point.expiry, point.strike) == (contract.expiry, contract.strike)]
        if len(matches) != 1:
            raise ValueError("equity option requires its exact expiry/strike volatility point")
        return matches[0]

    def volatility_by_quote_id(self, quote_id: str) -> EquityBlackVolatilityPoint:
        matches = [row for row in self.volatility_points if row.quote_id == quote_id]
        if len(matches) != 1:
            raise ValueError(f"missing explicitly selected volatility quote {quote_id!r}")
        return matches[0]

    def resolve(self, contract: EquityOptionContract,
                built_curves: Mapping[str, DatedCurve]) -> EquityOptionMarket:
        return EquityOptionMarket(
            self.configuration_id, self.spot, built_curves[self.discount_curve_id],
            built_curves[self.dividend_curve_id], self.volatility_for(contract), self.provenance,
            forecast_curve=built_curves[self.forecast_curve_id] if self.forecast_curve_id else None)


@dataclass(frozen=True, slots=True)
class NativeBondSecuritySettings:
    """Optional security-specific continuous spread and recovery-grid policy."""
    security_id: str
    security_spread: float
    spread_on_income_curve: bool = True
    recovery_timestep: str = "3M"

    def __post_init__(self):
        object.__setattr__(self, "security_id", _text(self.security_id, "security ID"))
        if isinstance(self.security_spread, bool) or not isfinite(float(self.security_spread)):
            raise ValueError("security spread must be finite")
        object.__setattr__(self, "security_spread", float(self.security_spread))
        if type(self.spread_on_income_curve) is not bool:
            raise ValueError("spread_on_income_curve must be bool")
        try:
            if ql.Period(self.recovery_timestep).length() <= 0:
                raise ValueError
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ValueError("recovery timestep must be a positive period") from exc


@dataclass(frozen=True, slots=True)
class NativeMbsSecuritySettings:
    """Optional security-specific continuous discount spread, not OAS."""

    security_id: str
    discount_spread: float

    def __post_init__(self):
        object.__setattr__(self, "security_id", _text(self.security_id, "MBS security ID"))
        if isinstance(self.discount_spread, bool) or not isfinite(float(self.discount_spread)):
            raise ValueError("MBS discount spread must be finite")
        object.__setattr__(self, "discount_spread", float(self.discount_spread))


@dataclass(frozen=True, slots=True)
class NativeCallableBondModelSelection:
    """Explicit fixed-bond exercise model for one identified security."""
    security_id: str
    model: CallableBondModel

    def __post_init__(self):
        object.__setattr__(self, "security_id", _text(self.security_id, "security ID"))
        if not isinstance(self.model, (HullWhiteCallableModel, G2CallableModel)):
            raise TypeError("typed HullWhiteCallableModel or G2CallableModel required")


@dataclass(frozen=True, slots=True)
class NativeConvertibleSettings:
    """Bind one security to its selected issuer spread, volatility and CRR steps.

    Equity spot, dividend and risk-free curves are selected through the same
    underlying inventory as equity options; no duplicate curve/spot inputs.
    The volatility quote is explicit, since the convertible consumes a
    constant coefficient at maturity rather than inferring a smile point.
    """
    configuration_id: str
    issuer_spread: IssuerCreditSpreadQuote
    volatility_quote_id: str
    time_steps: int
    provenance: str

    def __post_init__(self):
        for field in ("configuration_id", "volatility_quote_id", "provenance"):
            object.__setattr__(self, field, _text(getattr(self, field), field))
        if not isinstance(self.issuer_spread, IssuerCreditSpreadQuote):
            raise TypeError("typed convertible issuer spread required")
        if type(self.time_steps) is not int or self.time_steps < 2:
            raise ValueError("CRR time_steps must be integer >= 2")

    def resolve(self, contract: ConvertibleBondContract, equity: NativeEquityMarketSelection,
                built_curves: Mapping[str, DatedCurve]) -> ConvertibleBondMarket:
        if equity.forecast_curve_id not in {None, equity.discount_curve_id}:
            raise ValueError("convertible CRR model requires the equity forecast and discount curve to agree")
        volatility = equity.volatility_by_quote_id(self.volatility_quote_id)
        return ConvertibleBondMarket(
            self.configuration_id, equity.spot, built_curves[equity.discount_curve_id],
            built_curves[equity.discount_curve_id], built_curves[equity.dividend_curve_id],
            volatility, self.issuer_spread, f"{self.provenance}; equity:{equity.provenance}")


@dataclass(frozen=True, slots=True)
class NativeProductMarketInputs:
    """Selected product-specific market data alongside common yield curve inputs."""
    bond_credit: tuple[BondCreditTerms, ...] = ()
    bond_security: tuple[NativeBondSecuritySettings, ...] = ()
    equities: tuple[NativeEquityMarketSelection, ...] = ()
    callable_models: tuple[NativeCallableBondModelSelection, ...] = ()
    convertibles: tuple[NativeConvertibleSettings, ...] = ()
    inflation_curves: tuple[InflationCurve, ...] = ()
    mbs_security: tuple[NativeMbsSecuritySettings, ...] = ()

    def __post_init__(self):
        for name, cls, identity in (
            ("bond_credit", BondCreditTerms, lambda value: value.credit_curve_id),
            ("bond_security", NativeBondSecuritySettings, lambda value: value.security_id),
            ("equities", NativeEquityMarketSelection,
             lambda value: (value.spot.underlying_id, value.spot.currency)),
            ("callable_models", NativeCallableBondModelSelection, lambda value: value.security_id),
            ("convertibles", NativeConvertibleSettings, lambda value: value.issuer_spread.security_id),
            ("inflation_curves", InflationCurve, lambda value: value.curve_id),
            ("mbs_security", NativeMbsSecuritySettings, lambda value: value.security_id),
        ):
            values = tuple(getattr(self, name))
            if (any(not isinstance(value, cls) for value in values)
                    or len({identity(value) for value in values}) != len(values)):
                raise ValueError(f"{name} requires unique typed market identities")
            object.__setattr__(self, name, values)

    def credit_for(self, contract: BondContract) -> BondCreditTerms | None:
        if contract.credit_curve_id is None:
            return None
        matches = [row for row in self.bond_credit if row.credit_curve_id == contract.credit_curve_id]
        if len(matches) != 1:
            raise ValueError(f"missing bond credit curve {contract.credit_curve_id!r}")
        return matches[0]

    def security_for(self, contract: BondContract, *,
                     default_spread_on_income_curve: bool = True) -> NativeBondSecuritySettings:
        return next((row for row in self.bond_security if row.security_id == contract.security_id),
                    NativeBondSecuritySettings(
                        contract.security_id, 0.0, spread_on_income_curve=default_spread_on_income_curve))

    def equity_for(self, contract: EquityOptionContract | ConvertibleBondContract) -> NativeEquityMarketSelection:
        matches = [row for row in self.equities if
                   (row.spot.underlying_id, row.spot.currency) ==
                   (contract.underlying_id, contract.currency)]
        if len(matches) != 1:
            raise ValueError(f"missing equity market for {contract.underlying_id!r}")
        return matches[0]

    def mbs_security_for(self, contract: MbsPoolContract) -> NativeMbsSecuritySettings:
        return next((row for row in self.mbs_security if row.security_id == contract.security_id),
                    NativeMbsSecuritySettings(contract.security_id, 0.0))

    def inflation_for(self, contract: InflationBondContract) -> InflationCurve:
        matches = [curve for curve in self.inflation_curves if curve.curve_id == contract.inflation_curve_id]
        if len(matches) != 1:
            raise ValueError(f"missing CPI bond inflation curve {contract.inflation_curve_id!r}")
        curve = matches[0]
        if (curve.kind != "ZC" or curve.index_name != contract.index_name
                or curve.currency != contract.currency):
            raise ValueError("CPI bond requires selected ZC inflation curve matching index and currency")
        return curve

    def callable_model_for(self, contract: CallableBondContract) -> CallableBondModel:
        matches = [row.model for row in self.callable_models
                   if row.security_id == contract.security_id]
        if len(matches) != 1:
            raise ValueError(f"missing callable model for {contract.security_id!r}")
        return matches[0]

    def convertible_for(self, contract: ConvertibleBondContract) -> NativeConvertibleSettings:
        matches = [row for row in self.convertibles
                   if row.issuer_spread.security_id == contract.security_id]
        if len(matches) != 1:
            raise ValueError(f"missing convertible model/issuer spread for {contract.security_id!r}")
        return matches[0]

    def validate_trade(self, contract, market: MarketInputs, configuration: MarketConfiguration) -> None:
        """Validate selected role identities before materializing native curves."""
        supplied = {curve.curve_id: curve for curve in market.curves}

        def curve_id(value, label):
            if value not in supplied or supplied[value].currency != contract.currency:
                raise ValueError(f"{label} curve {value!r} does not match a supplied currency curve")

        if isinstance(contract, CallableBondContract):
            self.validate_trade(contract.bond, market, configuration)
            self.callable_model_for(contract)
            if ql.Period(self.security_for(contract.bond).recovery_timestep) != ql.Period("3M"):
                raise ValueError("callable tree does not support security recovery timestep settings")
        elif isinstance(contract, (BondForwardContract, BondRepoContract)):
            self.validate_trade(contract.bond, market, configuration)
            if ql.Period(self.security_for(contract.bond).recovery_timestep) != ql.Period("3M"):
                raise ValueError("bond financing does not support security recovery timestep settings")
            if isinstance(contract, BondForwardContract):
                curve_id(contract.discount_curve_id, "bond forward payoff discount")
                if not contract.bond.issue_date <= market.asof < contract.forward_maturity:
                    raise ValueError("bond forward requires issued bond and pre-maturity valuation")
            else:
                index = contract.cash_leg.index_name
                if index is not None:
                    if index not in configuration.projection_curves:
                        raise ValueError(f"missing repo financing projection binding for {index!r}")
                    curve_id(configuration.projection_curves[index], "repo financing projection")
        elif isinstance(contract, MbsPoolContract):
            curve_id(contract.discount_curve_id, "MBS discount")
            if contract.balance_date != market.asof:
                raise ValueError("MBS observed balance date differs from native market asof")
            if any(row.security_id == contract.security_id for row in self.bond_security):
                raise ValueError("MBS uses selected MBS discount spread, not ordinary bond security settings")
        elif isinstance(contract, InflationBondContract):
            self.validate_trade(contract.bond, market, configuration)
            curve = self.inflation_for(contract)
            if curve.asof != market.asof:
                raise ValueError("CPI bond inflation curve asof differs from native market asof")
            if ql.Period(self.security_for(contract.bond).recovery_timestep) != ql.Period("3M"):
                raise ValueError("CPI bond does not support security recovery timestep settings")
        elif isinstance(contract, ConvertibleBondContract):
            self.validate_trade(contract.bond, market, configuration)
            selected = self.equity_for(contract)
            settings = self.convertible_for(contract)
            point = selected.volatility_by_quote_id(settings.volatility_quote_id)
            if point.expiry != contract.exercise_date:
                raise ValueError("convertible volatility quote must match exercise maturity")
            if (selected.spot.asof != market.asof or settings.issuer_spread.asof != market.asof
                    or settings.issuer_spread.currency != contract.currency):
                raise ValueError("convertible issuer/equity market currency or asof differs")
            if contract.bond.reference_curve_id != selected.discount_curve_id:
                raise ValueError("convertible bond reference and selected equity discount curve must agree")
            curve_id(selected.dividend_curve_id, "convertible dividend")
            if selected.forecast_curve_id not in {None, selected.discount_curve_id}:
                raise ValueError("convertible CRR model requires the equity forecast and discount curve to agree")
            if any(row.security_id == contract.security_id for row in self.bond_security):
                raise ValueError("convertible uses selected issuer spread, not ordinary security spread settings")
        elif isinstance(contract, BondContract):
            if any(row.security_id == contract.security_id for row in self.mbs_security):
                raise ValueError("cash bonds do not use MBS discount spread settings")
            curve_id(contract.reference_curve_id, "bond reference")
            curve_id(contract.income_curve_id or contract.reference_curve_id, "bond income")
            for index in contract.floating_indices:
                if index not in configuration.projection_curves:
                    raise ValueError(f"missing bond projection binding for {index!r}")
                curve_id(configuration.projection_curves[index], "bond projection")
            credit = self.credit_for(contract)
            if credit is not None and credit.survival_curve.reference_date != market.asof:
                raise ValueError("bond credit curve reference date differs from native market asof")
        elif isinstance(contract, EquityOptionContract):
            selected = self.equity_for(contract)
            selected.volatility_for(contract)
            if selected.spot.asof != market.asof:
                raise ValueError("equity market asof differs from native market asof")
            curve_id(selected.discount_curve_id, "equity discount")
            curve_id(selected.dividend_curve_id, "equity dividend")
            if selected.forecast_curve_id is not None:
                curve_id(selected.forecast_curve_id, "equity forecast")


__all__ = ["NativeEquityMarketSelection", "NativeBondSecuritySettings", "NativeProductMarketInputs",
           "NativeCallableBondModelSelection", "NativeConvertibleSettings", "NativeMbsSecuritySettings"]
