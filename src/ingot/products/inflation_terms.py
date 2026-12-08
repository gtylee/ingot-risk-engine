"""Coupon-only CPI and year-on-year inflation swap terms."""
from __future__ import annotations

from dataclasses import dataclass, field

import QuantLib as ql

from ingot.cashflows.ore_swap import SwapLegInput
from ingot.cashflows.schedules import ScheduleCoupon, ScheduleTerms, compile_schedule
from ingot.conventions.inflation import inflation_index, inflation_interpolation
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _currency, _finite, _positive, _text
from ingot.errors import UnsupportedInputError


@dataclass(frozen=True, slots=True)
class InflationLegContract:
    """A schedule of uncollared CPI-indexed fixed or year-on-year coupons.

    The ScheduleTerms fixed_rate=0 is a date-only schedule placeholder:
    CPI coupon rate and CPI base are separate contract terms; YY coupons
    have gearing and spread. Principal exchanges, zero-coupon redemption,
    explicit publication roll and caps/floors are not represented here.
    """

    leg_number: int
    currency: str
    kind: str
    index_name: str
    schedule: ScheduleTerms
    observation_lag: str
    interpolation: str
    fixing_days: int = 0
    base_cpi: float | None = None
    fixed_rate: float | None = None
    gearing: float = 1.0
    spread: float = 0.0
    coupons: tuple[ScheduleCoupon, ...] = field(init=False, repr=False)

    def __post_init__(self):
        currency = _currency(self.currency, "inflation leg currency")
        index_name = _text(self.index_name, "inflation leg index")
        if inflation_index(index_name).currency().code() != currency:
            raise ValueError("inflation leg currency must match its named index")
        if self.kind not in {"CPI", "YY"}:
            raise UnsupportedInputError("only CPI and YY inflation coupon legs are supported")
        if type(self.leg_number) is not int or self.leg_number <= 0:
            raise ValueError("inflation leg number must be positive")
        if not isinstance(self.schedule, ScheduleTerms):
            raise TypeError("typed inflation coupon schedule required")
        if (self.schedule.fixed_rate != 0 or self.schedule.index_name is not None
                or self.schedule.spread != 0 or self.schedule.notional_initial_exchange
                or self.schedule.notional_final_exchange or self.schedule.notional_payment_lag
                or self.schedule.first_date or self.schedule.next_to_last_date):
            raise UnsupportedInputError("inflation coupon-only date schedule is required")
        lag = ql.Period(self.observation_lag)
        if lag.length() <= 0 or lag.units() not in {ql.Months, ql.Years}:
            raise UnsupportedInputError("inflation observation lag must be a positive month/year period")
        inflation_interpolation(self.interpolation)
        if type(self.fixing_days) is not int or self.fixing_days < 0:
            raise ValueError("inflation fixing days must be nonnegative")
        _finite(self.gearing, "inflation gearing")
        _finite(self.spread, "inflation spread")
        if self.kind == "CPI":
            _positive(self.base_cpi, "contractual CPI base")
            _finite(self.fixed_rate, "CPI fixed coupon rate")
            if self.fixing_days != 0 or self.gearing != 1 or self.spread != 0:
                raise UnsupportedInputError("CPI coupon needs zero fixing days and no gearing/spread")
        elif self.base_cpi is not None or self.fixed_rate is not None:
            raise ValueError("YY coupon does not have a contractual base CPI or fixed rate")
        coupons = compile_schedule(self.schedule)
        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "index_name", index_name)
        object.__setattr__(self, "coupons", coupons)


@dataclass(frozen=True, slots=True)
class InflationSwapContract:
    """One CPI or YY coupon leg and one same-currency term IBOR coupon leg."""

    trade_id: str
    inflation_leg: InflationLegContract
    floating_leg: SwapLegInput

    def __post_init__(self):
        trade_id = _text(self.trade_id, "inflation swap trade ID")
        object.__setattr__(self, "trade_id", trade_id)
        if not isinstance(self.inflation_leg, InflationLegContract) or not isinstance(self.floating_leg, SwapLegInput):
            raise TypeError("inflation swap requires typed inflation and nominal legs")
        if self.floating_leg.trade_id != trade_id:
            raise ValueError("floating leg trade identity differs from inflation swap")
        if self.floating_leg.currency != self.inflation_leg.currency:
            raise UnsupportedInputError("inflation swap legs must share a currency")
        if {self.floating_leg.leg_number, self.inflation_leg.leg_number} != {1, 2}:
            raise ValueError("inflation swap requires leg numbers 1 and 2")
        terms = self.floating_leg.terms
        if (terms.index_name is None or resolve_index(terms.index_name).overnight
                or terms.notional_initial_exchange or terms.notional_final_exchange):
            raise UnsupportedInputError("inflation swap nominal leg must be coupon-only term IBOR")

    @property
    def currency(self):
        return self.inflation_leg.currency
