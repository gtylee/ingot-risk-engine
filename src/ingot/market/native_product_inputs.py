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
from ingot.products.bond_terms import BondContract, BondCreditTerms


@dataclass(frozen=True, slots=True)
class NativeEquityMarketSelection:
    """One underlying's selected spot, exact volatility points and curve IDs."""
    configuration_id: str
    spot: EquitySpotQuote
    volatility_points: tuple[EquityBlackVolatilityPoint, ...]
    discount_curve_id: str
    dividend_curve_id: str
    provenance: str

    def __post_init__(self):
        for name in ("configuration_id", "discount_curve_id", "dividend_curve_id", "provenance"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if self.discount_curve_id == self.dividend_curve_id:
            raise ValueError("equity discount and dividend curve IDs must be distinct")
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

    def resolve(self, contract: EquityOptionContract,
                built_curves: Mapping[str, DatedCurve]) -> EquityOptionMarket:
        return EquityOptionMarket(
            self.configuration_id, self.spot, built_curves[self.discount_curve_id],
            built_curves[self.dividend_curve_id], self.volatility_for(contract), self.provenance)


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
class NativeProductMarketInputs:
    """Selected product-specific market data alongside common yield curve inputs."""
    bond_credit: tuple[BondCreditTerms, ...] = ()
    bond_security: tuple[NativeBondSecuritySettings, ...] = ()
    equities: tuple[NativeEquityMarketSelection, ...] = ()

    def __post_init__(self):
        for name, cls, identity in (
            ("bond_credit", BondCreditTerms, lambda value: value.credit_curve_id),
            ("bond_security", NativeBondSecuritySettings, lambda value: value.security_id),
            ("equities", NativeEquityMarketSelection,
             lambda value: (value.spot.underlying_id, value.spot.currency)),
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

    def security_for(self, contract: BondContract) -> NativeBondSecuritySettings:
        return next((row for row in self.bond_security if row.security_id == contract.security_id),
                    NativeBondSecuritySettings(contract.security_id, 0.0))

    def equity_for(self, contract: EquityOptionContract) -> NativeEquityMarketSelection:
        matches = [row for row in self.equities if
                   (row.spot.underlying_id, row.spot.currency) ==
                   (contract.underlying_id, contract.currency)]
        if len(matches) != 1:
            raise ValueError(f"missing equity market for {contract.underlying_id!r}")
        return matches[0]

    def validate_trade(self, contract, market: MarketInputs, configuration: MarketConfiguration) -> None:
        """Validate selected role identities before materializing native curves."""
        supplied = {curve.curve_id: curve for curve in market.curves}

        def curve_id(value, label):
            if value not in supplied or supplied[value].currency != contract.currency:
                raise ValueError(f"{label} curve {value!r} does not match a supplied currency curve")

        if isinstance(contract, BondContract):
            curve_id(contract.reference_curve_id, "bond reference")
            curve_id(contract.income_curve_id or contract.reference_curve_id, "bond income")
            if contract.coupon_terms is not None and contract.coupon_terms.index_name is not None:
                index = contract.coupon_terms.index_name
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


__all__ = ["NativeEquityMarketSelection", "NativeBondSecuritySettings", "NativeProductMarketInputs"]
