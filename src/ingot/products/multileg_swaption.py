"""ORE-compatible Black/Bachelier valuation for resolved multi-leg swaptions."""
from __future__ import annotations

from dataclasses import dataclass
from math import erfc, exp, isfinite, log, pi, sqrt
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql


@dataclass(frozen=True, slots=True)
class OptionLeg:
    """A resolved QuantLib leg and its payer direction."""

    cashflows: tuple[ql.CashFlow, ...]
    payer: bool

    def __post_init__(self) -> None:
        flows = tuple(self.cashflows)
        if (not isinstance(self.payer, bool) or not flows
                or any(not hasattr(flow, "date") or not hasattr(flow, "amount") for flow in flows)):
            raise ValueError("option leg needs cashflows and an explicit payer direction")
        object.__setattr__(self, "cashflows", flows)


@dataclass(frozen=True, slots=True)
class MultiLegSwaptionSpec:
    """Resolved multi-leg option terms and market handles, without source data."""

    asof: ql.Date
    exercise_date: ql.Date
    legs: tuple[OptionLeg, ...]
    discount_curve: ql.YieldTermStructureHandle
    volatility: ql.SwaptionVolatilityStructure
    settlement_type: int
    settlement_method: int
    position: float = 1.0
    premium_amount: float = 0.0
    premium_pay_date: ql.Date | None = None

    def __post_init__(self) -> None:
        legs = tuple(self.legs)
        if (not isinstance(self.asof, ql.Date) or not isinstance(self.exercise_date, ql.Date)
                or self.exercise_date < self.asof or not legs
                or any(not isinstance(leg, OptionLeg) for leg in legs)):
            raise ValueError("swaption needs a resolved date grid and option legs")
        if (not isinstance(self.discount_curve, ql.YieldTermStructureHandle)
                or not isinstance(self.volatility, ql.SwaptionVolatilityStructure)):
            raise ValueError("swaption pricing requires resolved discount and volatility handles")
        if (self.settlement_type not in {ql.Settlement.Physical, ql.Settlement.Cash}
                or (self.settlement_type, self.settlement_method) not in {
                    (ql.Settlement.Physical, ql.Settlement.PhysicalOTC),
                    (ql.Settlement.Cash, ql.Settlement.ParYieldCurve),
                    (ql.Settlement.Cash, ql.Settlement.CollateralizedCashPrice),
                }):
            raise ValueError("unsupported swaption settlement type or method")
        if not isfinite(self.position) or self.position == 0:
            raise ValueError("swaption position must be finite and nonzero")
        if not isfinite(self.premium_amount) or self.premium_amount < 0:
            raise ValueError("swaption premium must be finite and nonnegative")
        if (self.premium_amount and not isinstance(self.premium_pay_date, ql.Date)
                or not self.premium_amount and self.premium_pay_date is not None):
            raise ValueError("premium amount and payment date must be supplied together")
        object.__setattr__(self, "legs", legs)


@dataclass(frozen=True, slots=True)
class MultiLegSwaptionPrice:
    """Underlying-currency option and premium present values plus engine data."""

    option_pv: float
    premium_pv: float
    total_pv: float
    forward: float
    strike: float
    std_dev: float
    annuity: float
    underlying_npv: float
    additional_results: Mapping[str, float]

    def __post_init__(self) -> None:
        numbers = (self.option_pv, self.premium_pv, self.total_pv, self.forward,
                   self.strike, self.std_dev, self.annuity, self.underlying_npv)
        if any(not isfinite(value) for value in numbers):
            raise ValueError("multi-leg swaption result contains a nonfinite value")
        object.__setattr__(self, "additional_results",
                           MappingProxyType(dict(self.additional_results)))


@dataclass(frozen=True, slots=True)
class _CashflowInfo:
    fixed_rate: float | None
    floating_spread: float | None
    nominal: float | None
    accrual: float | None
    amount: float
    discount_factor: float
    pay_date: ql.Date
    accrual_start: ql.Date | None = None
    accrual_end: ql.Date | None = None


def _normal_cdf(value: float) -> float:
    return 0.5 * erfc(-value / sqrt(2.0))


def _normal_pdf(value: float) -> float:
    return exp(-0.5 * value * value) / sqrt(2.0 * pi)


def _year_month_length(start: ql.Date, end: ql.Date) -> tuple[float, ql.Period]:
    """QuantLib 1.44's date-based SwaptionVolatilityStructure::swapLength."""
    if end <= start:
        raise ValueError("swaption volatility period must have positive length")
    months = max(1, int((end - start) / 365.25 * 12.0 + 0.5))
    return months / 12.0, ql.Period(months, ql.Months)


def _cashflows(spec: MultiLegSwaptionSpec) -> tuple[list[_CashflowInfo], ql.DayCounter,
                                                     ql.Date, ql.Date]:
    infos: list[_CashflowInfo] = []
    fixed_day_count: ql.DayCounter | None = None
    earliest = ql.Date.maxDate()
    latest = ql.Date.minDate()
    for leg in spec.legs:
        sign = -1.0 if leg.payer else 1.0
        for flow in leg.cashflows:
            if flow.date() <= spec.exercise_date:
                continue
            coupon = ql.as_coupon(flow)
            if coupon is None:
                infos.append(_CashflowInfo(
                    None, None, None, None, float(flow.amount()) * sign,
                    float(spec.discount_curve.discount(flow.date())), flow.date(),
                ))
                continue
            accrual_start, accrual_end = coupon.accrualStartDate(), coupon.accrualEndDate()
            if accrual_end <= accrual_start or accrual_start < spec.exercise_date:
                continue
            fixed = ql.as_fixed_rate_coupon(flow)
            floating = ql.as_floating_rate_coupon(flow)
            fixed_rate = None
            floating_spread = None
            nominal = float(coupon.nominal()) * sign
            if fixed is not None:
                fixed_day_count = coupon.dayCounter()
                fixed_rate = float(fixed.rate())
            elif floating is not None:
                floating_spread = float(floating.spread())
            else:
                nominal = None
            accrual = float(coupon.accrualPeriod())
            amount = float(coupon.amount()) * sign
            infos.append(_CashflowInfo(
                fixed_rate, floating_spread, nominal, accrual, amount,
                float(spec.discount_curve.discount(coupon.date())), coupon.date(),
                accrual_start, accrual_end,
            ))
            earliest = min(earliest, accrual_start)
            latest = max(latest, accrual_end)
    if fixed_day_count is None or earliest == ql.Date.maxDate() or latest == ql.Date.minDate():
        raise ValueError("multi-leg option needs a future fixed coupon and exercise period")
    return infos, fixed_day_count, earliest, latest


def price_multileg_swaption(spec: MultiLegSwaptionSpec) -> MultiLegSwaptionPrice:
    """Price resolved option legs with ORE's BlackMultiLegOptionEngine rules.

    ORE's source engine aggregates signed coupon PVs and BPS, applies its
    floating-spread and simple-cashflow corrections, uses fixed-BPS direction
    for call/put selection, and selects physical or par-yield cash annuity.
    QuantLib prices the final Black or Bachelier option. The QuantLib 1.44
    Python bindings do not expose the engine's analytic derivative helpers,
    so the corresponding delta and vega are evaluated from their closed forms.
    """
    if not isinstance(spec, MultiLegSwaptionSpec):
        raise TypeError("resolved MultiLegSwaptionSpec is required")
    try:
        spec.discount_curve.currentLink()
    except RuntimeError as exc:
        raise ValueError("swaption discount curve is required") from exc
    if spec.discount_curve.referenceDate() != spec.asof:
        raise ValueError("swaption discount curve reference date differs from as-of")
    infos, fixed_day_count, earliest_start, latest_end = _cashflows(spec)

    fixed_bps = fixed_npv = 0.0
    weighted_fixed_numerator = weighted_fixed_denominator = 0.0
    floating_bps = floating_npv = 0.0
    weighted_spread_numerator = weighted_spread_denominator = 0.0
    simple_cashflow_npv = 0.0
    fixed_coupons: list[_CashflowInfo] = []
    for info in infos:
        if info.fixed_rate is not None:
            assert info.nominal is not None and info.accrual is not None
            weight = info.nominal * info.accrual * info.discount_factor
            weighted_fixed_numerator += info.fixed_rate * weight
            weighted_fixed_denominator += weight
            fixed_bps += weight
            fixed_npv += info.amount * info.discount_factor
            fixed_coupons.append(info)
        elif info.floating_spread is not None:
            assert info.nominal is not None and info.accrual is not None
            weight = info.nominal * info.accrual * info.discount_factor
            weighted_spread_numerator += info.floating_spread * weight
            weighted_spread_denominator += weight
            floating_bps += weight
            floating_npv += info.amount * info.discount_factor
        else:
            simple_cashflow_npv += info.amount * info.discount_factor
    if not fixed_coupons or abs(fixed_bps) <= 1e-16:
        raise ValueError("multi-leg option fixed coupons have zero or missing BPS")
    fixed_rates = {info.fixed_rate for info in fixed_coupons}
    weighted_fixed_rate = (
        fixed_npv / fixed_bps if len(fixed_rates) == 1
        else weighted_fixed_numerator / weighted_fixed_denominator
    )
    weighted_floating_spread = (
        weighted_spread_numerator / weighted_spread_denominator
        if abs(weighted_spread_denominator) > 1e-16 else 0.0
    )
    atm_forward = -floating_npv / fixed_bps
    spread_correction = weighted_floating_spread * abs(floating_bps / fixed_bps)
    effective_forward = atm_forward - spread_correction
    simple_cashflow_correction = simple_cashflow_npv / fixed_bps
    strike = weighted_fixed_rate - spread_correction + simple_cashflow_correction
    underlying_npv = fixed_npv + floating_npv + simple_cashflow_npv

    if (spec.settlement_type == ql.Settlement.Physical
            or spec.settlement_method == ql.Settlement.CollateralizedCashPrice):
        annuity = abs(fixed_bps)
    else:
        if 1.0 + effective_forward <= 0:
            raise ValueError("par-yield cash annuity requires 1 + forward > 0")
        par_rate = ql.InterestRate(effective_forward, fixed_day_count,
                                   ql.Compounded, ql.Annual)
        annuity = sum(
            abs(float(info.nominal)) * float(info.accrual)
            * float(par_rate.discountFactor(min(earliest_start, info.pay_date), info.pay_date))
            for info in fixed_coupons
        ) * float(spec.discount_curve.discount(earliest_start))

    swap_length, swap_period = _year_month_length(earliest_start, latest_end)
    exercise_time = float(spec.volatility.timeFromReference(spec.exercise_date))
    if not isfinite(exercise_time) or exercise_time <= 0:
        raise ValueError("swaption exercise time must be positive and finite")
    variance = (0.0 if spec.exercise_date == spec.asof else
                float(spec.volatility.blackVariance(spec.exercise_date, swap_period, strike)))
    if not isfinite(variance) or variance < 0:
        raise ValueError("swaption variance must be finite and nonnegative")
    std_dev = sqrt(variance)
    option_type = ql.Option.Put if fixed_bps > 0 else ql.Option.Call
    vol_type = spec.volatility.volatilityType()
    if vol_type == ql.Normal:
        option_undiscounted = float(ql.bachelierBlackFormula(
            option_type, strike, effective_forward, std_dev, annuity))
        d = 0.0 if std_dev == 0 else (effective_forward - strike) / std_dev
        delta = annuity * (_normal_cdf(d) if option_type == ql.Option.Call
                           else _normal_cdf(d) - 1.0)
        vega = sqrt(exercise_time) * annuity * _normal_pdf(d)
    elif vol_type == ql.ShiftedLognormal:
        displacement = float(spec.volatility.shift(spec.exercise_date, swap_period))
        if strike + displacement <= 0 or effective_forward + displacement <= 0:
            raise ValueError("shifted-lognormal forward and strike must be positive")
        option_undiscounted = float(ql.blackFormula(
            option_type, strike, effective_forward, std_dev, annuity, displacement))
        d1 = (0.0 if std_dev == 0 else
              log((effective_forward + displacement) / (strike + displacement)) / std_dev
              + 0.5 * std_dev)
        delta = annuity * (_normal_cdf(d1) if option_type == ql.Option.Call
                           else _normal_cdf(d1) - 1.0)
        vega = sqrt(exercise_time) * annuity * (effective_forward + displacement) * _normal_pdf(d1)
    else:
        raise ValueError(f"unsupported swaption volatility type {vol_type!r}")

    premium_pv = 0.0
    if spec.premium_pay_date is not None and spec.premium_pay_date >= spec.asof:
        premium_pv = (-spec.position * spec.premium_amount
                      * float(spec.discount_curve.discount(spec.premium_pay_date)))
    option_pv = spec.position * option_undiscounted
    total_pv = option_pv + premium_pv
    additional_results = {
        "spreadCorrection": spread_correction,
        "simpleCashflowCorrection": simple_cashflow_correction,
        "strike": strike,
        "atmForward": effective_forward,
        "underlyingNPV": underlying_npv,
        "annuity": annuity,
        "timeToExpiry": exercise_time,
        "impliedVolatility": std_dev / sqrt(exercise_time),
        "swapLength": swap_length,
        "stdDev": std_dev,
        "delta": delta,
        "vega": vega,
        "fixedNpv": fixed_npv,
        "fixedBps": fixed_bps,
        "weightedFixedRate": weighted_fixed_rate,
        "floatingNpv": floating_npv,
        "floatingBps": floating_bps,
        "weightedFloatingSpread": weighted_floating_spread,
        "simpleCfNpv": simple_cashflow_npv,
        "underlyingNpv": underlying_npv,
    }
    return MultiLegSwaptionPrice(
        option_pv, premium_pv, total_pv, effective_forward, strike, std_dev,
        annuity, underlying_npv, additional_results,
    )
