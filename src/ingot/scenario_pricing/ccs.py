"""Resolved cross-currency swap valuation on domestic-measure Gaussian paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.products.ccs import CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional
from ingot.simulation.domestic_gaussian_moments import DomesticGaussianMomentCache
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.domestic_transition import DomesticGaussianSpec
from ingot.simulation.lgm import DiscountCurve, LGM1F
from ingot.simulation.multicurrency import MultiCcyLgmParams


@dataclass(frozen=True, slots=True)
class CCSProjectionPeriod:
    """Source-resolved index dates and accrual on the model curve clock."""

    value_date: date
    maturity_date: date
    value_time: float
    maturity_time: float
    accrual: float

    def __post_init__(self) -> None:
        if (self.maturity_date <= self.value_date
                or not all(isfinite(value) for value in
                           (self.value_time, self.maturity_time, self.accrual))
                or self.value_time < 0 or self.maturity_time <= self.value_time
                or self.accrual <= 0):
            raise ValueError("CCS projection period dates, times, and accrual must be ordered")


@dataclass(frozen=True, slots=True)
class CCSPathPricingBindings:
    """Fully resolved inputs passed from source adapters into CCS valuation."""

    book: CCSContractBook
    paths: DomesticGaussianPaths
    models: MultiCcyLgmParams
    discount_curves: Mapping[str, DiscountCurve]
    projection_curves: Mapping[str, DiscountCurve]
    gaussian_spec: DomesticGaussianSpec
    observed_fixings: Mapping[tuple[str, date], float]
    historical_fx_per_foreign: Mapping[ResetNotional, float]
    reset_adjustments: Mapping[date, float]
    projection_periods: Mapping[tuple[str, int, int], CCSProjectionPeriod]

    def __post_init__(self) -> None:
        for name in ("discount_curves", "projection_curves", "observed_fixings",
                     "historical_fx_per_foreign", "reset_adjustments",
                     "projection_periods"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        currencies = {self.paths.domestic_currency, self.paths.foreign_currency}
        if (set(self.discount_curves) != currencies or set(self.models.ir_params) != currencies
                or not self.book.contracts or not self.projection_curves):
            raise ValueError("CCS pricing bindings require the two path currencies and source curves")
        if any(not isfinite(value) or value <= 0
               for value in self.historical_fx_per_foreign.values()):
            raise ValueError("historical reset FX bindings must be finite and positive")
        if any(not isfinite(value) or value <= 0 for value in self.reset_adjustments.values()):
            raise ValueError("future reset FX adjustments must be finite and positive")


@dataclass(frozen=True, slots=True)
class CCSCashflowPathLedger:
    trade_id: str
    flow_id: str
    kind: str
    payment_date: date
    currency: str
    local_amount: np.ndarray
    paid_amount_domestic: np.ndarray

    def __post_init__(self) -> None:
        for name in ("local_amount", "paid_amount_domestic"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite path vector")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.local_amount.shape != self.paid_amount_domestic.shape:
            raise ValueError("local and domestic paid flow path axes differ")


@dataclass(frozen=True, slots=True)
class CCSPathEconomics:
    marks: Mapping[str, np.ndarray]
    paid: Mapping[str, np.ndarray]
    ledger: tuple[CCSCashflowPathLedger, ...]


def _coupon_key(coupon: CCSCoupon) -> tuple[str, int, int]:
    return coupon.trade_id, coupon.leg_no, coupon.number


def _projection_rate_terms(coupon: CCSCoupon, period: CCSProjectionPeriod,
                           projection: DiscountCurve, discount: DiscountCurve,
                           model: LGM1F, model_time: float) -> tuple[float, float, float]:
    if coupon.index is None or coupon.fixing_date is None:
        raise ValueError("floating coupon index and fixing date are required")
    if not (model_time <= period.value_time < period.maturity_time
            and coupon.fixing_date <= period.value_date):
        raise ValueError("at-par index projection dates are not ordered")
    hv, he = model.H(period.value_time), model.H(period.maturity_time)
    fixing_time = discount.time_from_date(coupon.fixing_date)
    a = (projection.discount(period.value_time) / projection.discount(period.maturity_time)
         * exp(0.5 * (he * he - hv * hv) * model.zeta(fixing_time)))
    return a, he - hv, period.accrual


def _event_rate(coupon: CCSCoupon, row: int, date_index: Mapping[date, int],
                bindings: CCSPathPricingBindings,
                models: Mapping[str, LGM1F],
                terms_cache: dict[tuple[str, int, int], tuple[float, float, float]]) -> np.ndarray | float | None:
    if coupon.fixed_rate is not None:
        return coupon.fixed_rate
    if coupon.index is None or coupon.fixing_date is None:
        raise ValueError("source floating coupon lost its index fixing")
    paths = bindings.paths
    asof, day = paths.grid.calendar_dates[0], paths.grid.calendar_dates[row]
    if coupon.fixing_date <= asof:
        return float(bindings.observed_fixings[coupon.index, coupon.fixing_date])
    if day >= coupon.fixing_date:
        fixing_row = date_index[coupon.fixing_date]
        fixing_time = paths.grid.model_times[fixing_row]
        key = _coupon_key(coupon)
        if key not in terms_cache:
            terms_cache[key] = _projection_rate_terms(
                coupon, bindings.projection_periods[key],
                bindings.projection_curves[coupon.index],
                bindings.discount_curves[coupon.currency], models[coupon.currency],
                fixing_time)
        a, b, tau = terms_cache[key]
        state = (paths.rate_domestic if coupon.currency == paths.domestic_currency
                 else paths.rate_foreign)[fixing_row]
        return (a * np.exp(b * state) - 1.0) / tau
    return None


def price_ccs_path_economics(bindings: CCSPathPricingBindings) -> CCSPathEconomics:
    """Value resolved CCS coupons and principals on the supplied path grid."""
    book, paths = bindings.book, bindings.paths
    domestic, foreign = paths.domestic_currency, paths.foreign_currency
    indices = {day: row for row, day in enumerate(paths.grid.calendar_dates)}
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    asof = dates[0]
    moments = DomesticGaussianMomentCache(bindings.gaussian_spec, paths)
    lgm = {domestic: LGM1F(bindings.models.ir_params[domestic]),
           foreign: LGM1F(bindings.models.ir_params[foreign])}
    marks = {contract.trade_id: np.zeros(paths.log_fx_spot.shape)
             for contract in book.contracts}
    paid = {contract.trade_id: np.zeros(paths.log_fx_spot.shape)
            for contract in book.contracts}
    ledger: list[CCSCashflowPathLedger] = []
    rate_terms: dict[tuple[str, int, int], tuple[float, float, float]] = {}

    def fx_at_reset(reset: ResetNotional | None, row: int) -> np.ndarray | None:
        if reset is None:
            return None
        if reset.fixing_date <= asof:
            source = bindings.historical_fx_per_foreign[reset]
            return np.full(len(paths.identity.path_ids), source)
        if dates[row] >= reset.fixing_date:
            adjustment = bindings.reset_adjustments[reset.fixing_date]
            return paths.fx_spot[indices[reset.fixing_date]] * adjustment
        return None

    def add_expected_mark(trade_id: str, pay_date: date, currency: str, row: int,
                          coupon: CCSCoupon | None = None,
                          event: CCSPrincipalEvent | None = None) -> None:
        day, t = dates[row], times[row]
        pay_t = times[indices[pay_date]]
        base_terms: dict[tuple[str, float], float] = {("DOMESTIC_ACCOUNT", pay_t): -1.0}
        if currency == foreign:
            base_terms[("FX", pay_t)] = base_terms.get(("FX", pay_t), 0.0) + 1.0
        elif currency != domestic:
            raise ValueError(f"unsupported CCS cashflow currency {currency}")

        reset = coupon.reset_notional if coupon is not None else (
            event.reset_notional if event is not None else None)
        reset_value = fx_at_reset(reset, row)
        reset_adjustment = 1.0
        if reset is None:
            notional_factor = (coupon.fixed_notional if coupon is not None
                               and coupon.fixed_notional is not None else 1.0)
        elif reset_value is not None:
            notional_factor = reset.foreign_amount * reset_value
        else:
            notional_factor = reset.foreign_amount
            reset_fix_time = times[indices[reset.fixing_date]]
            base_terms[("FX", reset_fix_time)] = base_terms.get(
                ("FX", reset_fix_time), 0.0) + 1.0
            reset_adjustment = bindings.reset_adjustments[reset.fixing_date]

        if event is not None:
            direction = event.leg_direction * (-1.0 if event.payer else 1.0)
            if event.fixed_notional is not None:
                notional_factor = direction * event.fixed_notional
            else:
                notional_factor *= direction
            marks[trade_id][row] += (notional_factor * reset_adjustment
                                     * moments.expectation(row, base_terms))
            return

        assert coupon is not None
        sign = -1.0 if coupon.payer else 1.0
        if coupon.fixed_rate is not None:
            coupon_value = coupon.fixed_rate + coupon.spread
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual * coupon_value
                                     * reset_adjustment * moments.expectation(row, base_terms))
            return
        if coupon.index is None or coupon.fixing_date is None:
            raise ValueError("source floating coupon is incomplete")
        rate_value = _event_rate(coupon, row, indices, bindings, lgm, rate_terms)
        if rate_value is not None:
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual
                * (rate_value + coupon.spread) * reset_adjustment
                * moments.expectation(row, base_terms))
            return
        fixing_t = times[indices[coupon.fixing_date]]
        key = _coupon_key(coupon)
        if key not in rate_terms:
            rate_terms[key] = _projection_rate_terms(
                coupon, bindings.projection_periods[key],
                bindings.projection_curves[coupon.index],
                bindings.discount_curves[coupon.currency], lgm[coupon.currency], fixing_t)
        a, b, tau = rate_terms[key]
        rate_kind = "DOMESTIC_RATE" if coupon.currency == domestic else "FOREIGN_RATE"
        rate_terms_plus = dict(base_terms)
        rate_terms_plus[(rate_kind, fixing_t)] = b
        first = moments.expectation(row, rate_terms_plus)
        second = moments.expectation(row, base_terms)
        marks[trade_id][row] += (sign * notional_factor * coupon.accrual
            * reset_adjustment
            * (a / tau * first + (coupon.spread - 1.0 / tau) * second))

    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= asof:
                continue
            pay_row = indices[coupon.payment_date]
            rate_value = _event_rate(coupon, pay_row, indices, bindings, lgm, rate_terms)
            if rate_value is None:
                raise ValueError("payment grid precedes the source coupon fixing")
            if isinstance(rate_value, np.ndarray):
                coupon_rate = rate_value
            else:
                coupon_rate = np.full(len(paths.identity.path_ids), float(rate_value))
            reset_value = fx_at_reset(coupon.reset_notional, pay_row)
            notional = (np.full(len(paths.identity.path_ids), coupon.fixed_notional)
                        if coupon.reset_notional is None else
                        coupon.reset_notional.foreign_amount * reset_value)
            if notional is None:
                raise ValueError("coupon payment lacks a resolved reset fixing")
            local = (-1.0 if coupon.payer else 1.0) * notional * coupon.accrual * (
                coupon_rate + coupon.spread)
            fx_payment = paths.fx_spot[pay_row] if coupon.currency == foreign else 1.0
            domestic_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += domestic_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id,
                f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon", "coupon",
                coupon.payment_date, coupon.currency, local, domestic_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, coupon.payment_date,
                                  coupon.currency, row, coupon=coupon)
        for event in contract.principal_events:
            if event.payment_date <= asof:
                continue
            pay_row = indices[event.payment_date]
            reset_value = fx_at_reset(event.reset_notional, pay_row)
            if event.fixed_notional is not None:
                local = np.full(len(paths.identity.path_ids), event.signed_amount())
            else:
                if reset_value is None:
                    raise ValueError("principal payment lacks a resolved reset fixing")
                direction = event.leg_direction * (-1.0 if event.payer else 1.0)
                local = direction * event.reset_notional.foreign_amount * reset_value
            fx_payment = paths.fx_spot[pay_row] if event.currency == foreign else 1.0
            domestic_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += domestic_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id, event.event_id,
                "principal", event.payment_date, event.currency, local, domestic_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, event.payment_date, event.currency,
                                  row, event=event)

    return CCSPathEconomics(marks, paid, tuple(ledger))
