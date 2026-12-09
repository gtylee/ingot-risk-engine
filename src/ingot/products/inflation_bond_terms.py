"""Typed constant-face CPI-linked bond contract and nominal-price result."""
from __future__ import annotations

from dataclasses import dataclass, field

import QuantLib as ql

from ingot.cashflows.schedules import ScheduleCoupon, compile_schedule
from ingot.conventions.inflation import inflation_index, inflation_interpolation
from ingot.domain.validation import _positive, _text
from ingot.errors import UnsupportedInputError
from ingot.products.bond_terms import BondContract, BondPrice


@dataclass(frozen=True, slots=True)
class InflationBondContract:
    """One bullet bond with independently specified coupon and principal indexation.

    Base CPI is the contractual level (e.g. issue reference index), never the
    inflation curve's rolling base. Coupon rates are the real fixed rates in
    ``bond.coupon_terms``. A par deflation floor applies to the indexed redemption
    ratio only; an unresolved future floor requires a separate CPI option model
    and is rejected by the deterministic pricer.
    """

    bond: BondContract
    index_name: str
    inflation_curve_id: str
    base_cpi: float
    observation_lag: str
    interpolation: str
    coupon_indexed: bool
    redemption_indexed: bool
    deflation_floor: bool
    coupons: tuple[ScheduleCoupon, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bond, BondContract):
            raise TypeError("typed underlying bond terms required")
        if self.bond.has_extended_cashflows:
            raise UnsupportedInputError("CPI bond requires constant-face, single-leg, non-ex-coupon cashflows")
        index_name = _text(self.index_name, "inflation index name")
        object.__setattr__(self, "index_name", index_name)
        object.__setattr__(self, "inflation_curve_id", _text(self.inflation_curve_id, "inflation curve ID"))
        if self.bond.currency != inflation_index(index_name).currency().code():
            raise ValueError("bond currency must match its named CPI index")
        _positive(self.base_cpi, "contractual base CPI")
        try:
            lag = ql.Period(self.observation_lag)
            valid_lag = lag.length() > 0 and lag.units() in {ql.Months, ql.Years}
        except (TypeError, RuntimeError):
            valid_lag = False
        if not valid_lag:
            raise UnsupportedInputError("CPI bond observation lag must be positive months/years")
        inflation_interpolation(self.interpolation)
        if any(type(flag) is not bool for flag in
               (self.coupon_indexed, self.redemption_indexed, self.deflation_floor)):
            raise ValueError("bond indexation and deflation floor must be explicitly boolean")
        terms = self.bond.coupon_terms
        if terms is None and self.coupon_indexed:
            raise ValueError("redemption-only bond cannot index nonexistent coupons")
        if not (self.coupon_indexed or self.redemption_indexed):
            raise ValueError("CPI bond must index a coupon or redemption")
        if self.deflation_floor and not self.redemption_indexed:
            raise ValueError("deflation floor requires indexed redemption")
        if self.bond.credit_curve_id is not None:
            raise UnsupportedInputError("CPI bond credit/recovery convention is not supported")
        if terms is not None and (terms.fixed_rate is None or terms.index_name is not None
                                  or terms.fixing_days is not None):
            raise UnsupportedInputError("CPI bond coupon requires one fixed-rate schedule")
        object.__setattr__(self, "coupons", compile_schedule(terms) if terms is not None else ())

    @property
    def currency(self) -> str:
        return self.bond.currency

    @property
    def trade_id(self) -> str:
        return self.bond.trade_id

    @property
    def security_id(self) -> str:
        return self.bond.security_id


@dataclass(frozen=True, slots=True)
class InflationBondPrice(BondPrice):
    """Inflation-adjusted nominal monetary values and per-100 original face quotes.

    These are *not* market real-price quotes (which require a separate index
    ratio quotation conversion). Nominal bond price roles retain their meaning.
    """

    inflation_curve_identity: str
    contractual_base_cpi: float


__all__ = ["InflationBondContract", "InflationBondPrice"]
