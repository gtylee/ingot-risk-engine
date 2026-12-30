"""Bounded zero-coupon fixed versus CPI redemption valuation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite, pow

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.conventions.inflation import inflation_fixing_scope, inflation_index, inflation_interpolation
from ingot.market.inflation import InflationCurve
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.errors import UnsupportedInputError
from ingot.domain.validation import _currency


@dataclass(frozen=True, slots=True)
class ZeroCouponCpiContract:
    """One compounded fixed redemption and one final indexed CPI redemption."""

    trade_id: str
    currency: str
    index_name: str
    notional: float
    fixed_rate: float
    fixed_compounding: str
    fixed_years: int
    fixed_payer: bool
    fixed_accrual_start: date
    fixed_accrual_end: date
    fixed_payment_date: date
    cpi_payer: bool
    cpi_payment_date: date
    base_cpi: float
    observation_lag: str
    interpolation: str

    def __post_init__(self):
        if (not self.trade_id or not self.currency or not self.index_name
                or not isfinite(self.notional) or self.notional <= 0
                or not isfinite(self.fixed_rate) or self.fixed_rate <= -1
                or self.fixed_compounding != "Compounded"
                or type(self.fixed_years) is not int or self.fixed_years <= 0
                or type(self.fixed_payer) is not bool or type(self.cpi_payer) is not bool
                or self.fixed_payer == self.cpi_payer
                or self.fixed_accrual_end <= self.fixed_accrual_start
                or not isfinite(self.base_cpi) or self.base_cpi <= 0):
            raise ValueError("invalid bounded zero-coupon CPI contract")
        if (self.fixed_payment_date != self.cpi_payment_date
                or inflation_index(self.index_name).currency().code() != self.currency):
            raise UnsupportedInputError("zero-coupon fixed and CPI redemptions must share payment date/currency")
        ql.Period(self.observation_lag)
        inflation_interpolation(self.interpolation)


@dataclass(frozen=True, slots=True)
class ZeroCouponCpiMarket:
    asof: date
    discount_curve: DatedCurve
    inflation_curve: InflationCurve
    local_to_base_fx: float
    base_currency: str

    def __post_init__(self):
        object.__setattr__(self, "base_currency", _currency(self.base_currency, "CPI base currency"))
        if (self.discount_curve.currency != self.inflation_curve.currency
                or self.asof != self.inflation_curve.asof
                or self.asof != self.discount_curve.knots[0][0]
                or not isfinite(self.local_to_base_fx) or self.local_to_base_fx <= 0
                or (self.discount_curve.currency == self.base_currency
                    and self.local_to_base_fx != 1.0)):
            raise ValueError("zero-coupon CPI market roles do not match")


@dataclass(frozen=True, slots=True)
class ZeroCouponCpiCashflow:
    trade_id: str
    leg_number: int
    payment_date: date
    flow_type: str
    signed_amount: float
    currency: str
    signed_npv: float
    coupon_rate: float | None
    accrual_fraction: float | None
    accrual_start: date | None
    accrual_end: date | None
    notional: float | None
    fixing_date: date | None
    fixing_value: float | None
    discount_factor: float


@dataclass(frozen=True, slots=True)
class ZeroCouponCpiPrice:
    trade_id: str
    currency: str
    npv: float
    cashflows: tuple[ZeroCouponCpiCashflow, ZeroCouponCpiCashflow]


def _year_counter_fraction(start: date, end: date) -> float:
    """QuantExt YearCounter: Actual/Actual(ISDA) rounded to nearest year."""
    raw = day_counter("ACT/ACT").yearFraction(
        ql.Date.from_date(start), ql.Date.from_date(end))
    return float(int(raw + 0.5))


def price_zero_coupon_cpi(contract: ZeroCouponCpiContract,
                          market: ZeroCouponCpiMarket) -> ZeroCouponCpiPrice:
    """Value only the proven one-period compounded fixed/CPI redemption shape."""
    if not isinstance(contract, ZeroCouponCpiContract) or not isinstance(market, ZeroCouponCpiMarket):
        raise TypeError("typed zero-coupon CPI contract and market are required")
    curve = market.inflation_curve
    if (contract.currency != curve.currency or contract.index_name != curve.index_name
            or curve.kind != "ZC"):
        raise ValueError("zero-coupon CPI contract/index/curve roles do not match")
    dc_fraction = _year_counter_fraction(contract.fixed_accrual_start,
                                         contract.fixed_accrual_end)
    if dc_fraction != contract.fixed_years:
        raise UnsupportedInputError("zero-coupon fixed YearCounter does not match the supported integral term")
    fixed_sign = -1.0 if contract.fixed_payer else 1.0
    cpi_sign = -1.0 if contract.cpi_payer else 1.0
    fixed_amount = fixed_sign * contract.notional * pow(1.0 + contract.fixed_rate, dc_fraction)
    qasof = ql.Date.from_date(market.asof)
    discount_dates, discount_factors = zip(*market.discount_curve.knots)
    discount = DiscountCurveNodes(discount_dates, discount_factors).to_quantlib(
        day_counter(market.discount_curve.day_count),
        extrapolate=market.discount_curve.extrapolate)
    payment = ql.Date.from_date(contract.cpi_payment_date)
    discount_factor = 1.0 if contract.cpi_payment_date <= market.asof else float(discount.discount(payment))
    lag = ql.Period(contract.observation_lag)
    interpolation = inflation_interpolation(contract.interpolation)
    with inflation_fixing_scope(curve.asof, curve.index_name, curve.history) as zero_index:
        ts = curve.to_quantlib()
        index = inflation_index(curve.index_name, ql.ZeroInflationTermStructureHandle(ts))
        fixing_date = (payment - lag).to_date()
        fixing = float(ql.CPI.laggedFixing(index, payment, lag, interpolation))
    cpi_amount = cpi_sign * contract.notional * fixing / contract.base_cpi
    settled = contract.cpi_payment_date <= market.asof
    if settled:
        fixed_npv = cpi_npv = 0.0
    else:
        fixed_npv, cpi_npv = fixed_amount * discount_factor, cpi_amount * discount_factor
    rows = (
        ZeroCouponCpiCashflow(contract.trade_id, 1, contract.fixed_payment_date,
                              "Interest", fixed_amount, contract.currency, fixed_npv,
                              contract.fixed_rate, dc_fraction, contract.fixed_accrual_start,
                              contract.fixed_accrual_end, contract.notional, None, None,
                              discount_factor),
        ZeroCouponCpiCashflow(contract.trade_id, 2, contract.cpi_payment_date,
                              "Index", cpi_amount, contract.currency, cpi_npv,
                              None, None, None, None, None, fixing_date, fixing,
                              discount_factor),
    )
    return ZeroCouponCpiPrice(contract.trade_id, contract.currency,
                              fsum(row.signed_npv for row in rows), rows)
