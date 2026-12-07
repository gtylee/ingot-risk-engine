"""Gaussian LGM swaption valuation and resolved-curve validation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from math import erfc, exp, isfinite, pi, sqrt

import numpy as np

from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.calibration.lgm.types import (
    FloatingCoupon, SwaptionInstrument, SwaptionPriceDiagnostics,
)
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation import LGM1F, LGMParams


@dataclass(frozen=True, slots=True)
class _BondNode:
    discount_ratio: float
    discount: float
    loading: float


@dataclass(frozen=True, slots=True)
class _FixedPayment:
    accrual: float
    bond: _BondNode


@dataclass(frozen=True, slots=True)
class _FloatingPayment:
    coupon: FloatingCoupon
    value: _BondNode
    maturity: _BondNode
    payment: _BondNode
    p_value: float
    p_maturity: float
    p_payment: float
    fixing_time: float
    projection_ratio: float
    accrual: float
    coupon_scale: float


@dataclass(frozen=True, slots=True)
class _PricingContext:
    instrument: SwaptionInstrument
    asof: date
    kappa: float
    curve_identity: int
    projection_identity: int | None
    expiry_discount: float
    fixed_payments: tuple[_FixedPayment, ...]
    floating_payments: tuple[_FloatingPayment, ...]


@lru_cache(maxsize=8)
def _gaussian_legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _prepare_pricing_context(
    inst: SwaptionInstrument,
    asof: date,
    curve: DateDiscountCurve,
    kappa: float,
    projection_curve: DateDiscountCurve | None = None,
) -> _PricingContext:
    """Cache curve dates, model times and contractual terms for repeated prices."""
    basis = 360.0 if inst.convention.model_day_count.upper() == "ACT/360" else 365.0
    loading_model = LGM1F(LGMParams.constant(
        0.0, kappa, model_reference_date=asof,
        model_day_counter=inst.convention.model_day_count,
        provenance="manual-pricing-context",
    ))
    time_cache: dict[date, float] = {}
    loading_cache: dict[date, float] = {}
    discount_cache: dict[tuple[int, date], float] = {}

    def model_time(day: date) -> float:
        if day not in time_cache:
            time_cache[day] = (day - asof).days / basis
        return time_cache[day]

    def loading(day: date) -> float:
        if day not in loading_cache:
            loading_cache[day] = loading_model.H(model_time(day))
        return loading_cache[day]

    def discount(source: DateDiscountCurve, day: date) -> float:
        key = id(source), day
        if key not in discount_cache:
            discount_cache[key] = float(source.discount_date(day))
        return discount_cache[key]

    expiry_discount = discount(curve, inst.quote.expiry)

    def bond_node(day: date) -> _BondNode:
        p = discount(curve, day)
        return _BondNode(p / expiry_discount, p, loading(day))

    fixed_payments = tuple(
        _FixedPayment(accrual, bond_node(payment_date))
        for accrual, payment_date in zip(
            inst.schedule.accrual_fractions, inst.schedule.payment_dates)
    )
    floating_payments = []
    for coupon in inst.floating_schedule:
        maturity_date = (coupon.accrual_end if inst.convention.coupon_projection == "at_par"
                         else coupon.index_maturity_date)
        accrual = (coupon.coupon_accrual if inst.convention.coupon_projection == "at_par"
                   else coupon.index_accrual)
        coupon_scale = (1.0 if inst.convention.coupon_projection == "at_par"
                        else coupon.coupon_accrual / coupon.index_accrual)
        p_value = discount(curve, coupon.value_date)
        p_maturity = discount(curve, maturity_date)
        p_payment = discount(curve, coupon.payment_date)
        projection_ratio = 1.0
        if projection_curve is not None:
            projection_ratio = (
                discount(projection_curve, coupon.value_date)
                / discount(projection_curve, maturity_date)
                * p_maturity / p_value
            )
        floating_payments.append(_FloatingPayment(
            coupon=coupon,
            value=bond_node(coupon.value_date),
            maturity=bond_node(maturity_date),
            payment=bond_node(coupon.payment_date),
            p_value=p_value,
            p_maturity=p_maturity,
            p_payment=p_payment,
            fixing_time=model_time(coupon.fixing_date),
            projection_ratio=projection_ratio,
            accrual=accrual,
            coupon_scale=coupon_scale,
        ))
    return _PricingContext(
        inst, asof, kappa, id(curve),
        None if projection_curve is None else id(projection_curve),
        expiry_discount, fixed_payments, tuple(floating_payments),
    )


def _price_details(
    inst: SwaptionInstrument,
    asof: date,
    curve: DateDiscountCurve,
    alpha_times: tuple[float, ...],
    alpha_values: tuple[float, ...],
    kappa: float,
    order: int,
    tail_cutoff: float = 10.0,
    projection_curve: DateDiscountCurve | None = None,
    context: _PricingContext | None = None,
) -> tuple[float, float]:
    if context is None:
        context = _prepare_pricing_context(inst, asof, curve, kappa, projection_curve)
    elif (context.instrument is not inst or context.asof != asof or context.kappa != kappa
          or context.curve_identity != id(curve)
          or context.projection_identity != (None if projection_curve is None else id(projection_curve))):
        raise ValueError("prepared LGM pricing context does not match the instrument or curves")
    model = LGM1F(LGMParams(alpha_times=alpha_times,alpha_values=alpha_values,kappa_times=(),kappa_values=(kappa,),
                            model_reference_date=asof,model_day_counter=inst.convention.model_day_count,
                            provenance="manual-calibration-price"))
    t = inst.expiry_time
    zeta = model.zeta(t)
    h_t = model.H(t)
    fixing_convexities = []
    for terms in context.floating_payments:
        if terms.fixing_time < t - 1e-14:
            raise ValueError("floating fixing precedes swaption exercise")
        variance = max(0.0, model.zeta(terms.fixing_time) - zeta)
        h_value = terms.value.loading
        h_maturity = terms.maturity.loading
        h_payment = terms.payment.loading
        fixing_convexities.append(exp(
            (h_maturity - h_value) * (h_maturity - h_payment) * variance))

    def signed_z(z):
        x = sqrt(zeta)*z
        annuity = 0.0
        for terms in context.fixed_payments:
            h = terms.bond.loading
            annuity += terms.accrual * terms.bond.discount_ratio * np.exp(
                -(h - h_t) * x - 0.5 * (h * h - h_t * h_t) * zeta)
        floating=0.0
        for terms, convexity in zip(context.floating_payments, fixing_convexities):
            coupon = terms.coupon
            # Euribor fixing forecast uses its value and index maturity dates.
            # Apply that fixing over the coupon's contractual accrual period.
            h_value = terms.value.loading
            h_maturity = terms.maturity.loading
            h_payment = terms.payment.loading
            value = terms.value.discount_ratio * np.exp(
                -(h_value - h_t) * x - 0.5 * (h_value * h_value - h_t * h_t) * zeta)
            maturity = terms.maturity.discount_ratio * np.exp(
                -(h_maturity - h_t) * x
                - 0.5 * (h_maturity * h_maturity - h_t * h_t) * zeta)
            payment = terms.payment.discount_ratio * np.exp(
                -(h_payment - h_t) * x
                - 0.5 * (h_payment * h_payment - h_t * h_t) * zeta)
            forward = (terms.projection_ratio * convexity * value / maturity - 1.0) / terms.accrual
            floating+=(forward*coupon.coupon_accrual+coupon.spread*coupon.coupon_accrual)*payment
        return floating-inst.quote.strike*annuity
    def payoff_z(z):
        x=sqrt(zeta)*z
        payer_value=signed_z(z)
        payoff=max(payer_value if inst.quote.payer else -payer_value,0.0)
        return payoff*context.expiry_discount*exp(-h_t*x-0.5*h_t*h_t*zeta)
    if zeta <= 1e-24:
        price = payoff_z(0.0)
    else:
        # Split the Gaussian integral at the exercise boundary so quadrature
        # never integrates across the payoff kink. Ten standard deviations
        # bound omitted normal tail probability below 1.6e-23.
        left, right = -tail_cutoff, tail_cutoff
        fl, fr = signed_z(left), signed_z(right)
        if (fl <= 0 < fr) or (fr <= 0 < fl):
            lo, hi = left, right
            for _ in range(100):
                mid=(lo+hi)/2
                fm=signed_z(mid)
                if (fm > 0) == (fl > 0): lo=mid
                else: hi=mid
            boundary=(lo+hi)/2
            segments=((left,boundary),(boundary,right))
        else:
            segments=((left,right),)
        nodes, weights=_gaussian_legendre_rule(order)
        total=0.0
        for a,b in segments:
            if b-a <= 1e-14: continue
            zs=(a+b)/2+(b-a)*nodes/2
            values=np.asarray([payoff_z(float(z)) for z in zs])
            total += (b-a)/2*float(np.dot(weights,values*np.exp(-0.5*zs*zs)/sqrt(2*pi)))
        price=total
    if not isfinite(price): raise ArithmeticError("non-finite Gaussian LGM price")
    # Since payoff/N is bounded by the sum of absolute discounted bond terms,
    # compute a direct Gaussian tail bound for the omitted weighted payoff.
    def sf(x): return 0.5*erfc(x/sqrt(2.0))
    tail_bound=0.0
    def add_tail_bound(coefficient: float, linear_h: float, quadratic_h: float):
        nonlocal tail_bound
        shift=linear_h*sqrt(zeta)
        factor=abs(coefficient)*exp(0.5*(shift*shift-quadratic_h*zeta))
        tail_bound += factor*(sf(tail_cutoff+shift)+sf(tail_cutoff-shift))
    for terms, convexity in zip(context.floating_payments, fixing_convexities):
        coupon = terms.coupon
        h_value = terms.value.loading
        h_maturity = terms.maturity.loading
        h_payment = terms.payment.loading
        ratio_coefficient=(terms.coupon_scale*terms.projection_ratio
                           *convexity*terms.p_value*terms.p_payment/terms.p_maturity)
        add_tail_bound(ratio_coefficient,h_value-h_maturity+h_payment,h_value*h_value-h_maturity*h_maturity+h_payment*h_payment)
        add_tail_bound(-terms.coupon_scale*terms.p_payment,h_payment,h_payment*h_payment)
        if coupon.spread:
            add_tail_bound(coupon.spread*coupon.coupon_accrual*terms.p_payment,h_payment,h_payment*h_payment)
    for terms in context.fixed_payments:
        h = terms.bond.loading
        add_tail_bound(-inst.quote.strike*terms.accrual*terms.bond.discount,
                       h,h*h)
    return price,tail_bound


def _price(
    inst: SwaptionInstrument,
    asof: date,
    curve: DateDiscountCurve,
    alpha_times: tuple[float, ...],
    alpha_values: tuple[float, ...],
    kappa: float,
    order: int,
    projection_curve: DateDiscountCurve | None = None,
    context: _PricingContext | None = None,
) -> float:
    return _price_details(
        inst, asof, curve, alpha_times, alpha_values, kappa, order,
        projection_curve=projection_curve, context=context,
    )[0]


def price_swaption(inst: SwaptionInstrument, asof: date, curve: DateDiscountCurve, params: LGMParams, *, quadrature_order: int = 160, projection_curve: DateDiscountCurve | None = None) -> float:
    return price_swaption_diagnostics(inst,asof,curve,params,quadrature_order=quadrature_order,projection_curve=projection_curve).price


def price_swaption_diagnostics(inst: SwaptionInstrument, asof: date, curve: DateDiscountCurve, params: LGMParams, *, quadrature_order: int = 160, quadrature_tolerance: float = 1e-9, tail_tolerance: float = 1e-12, projection_curve: DateDiscountCurve | None = None) -> SwaptionPriceDiagnostics:
    if inst.asof != asof: raise ValueError("instrument asof does not match pricing asof")
    if params.model_reference_date!=asof: raise ValueError("LGM parameter reference date does not match instrument")
    if canonical_day_counter(inst.convention.model_day_count)!=params.model_day_counter: raise ValueError("LGM parameter model day counter does not match instrument")
    if source_curve_digest(curve)!=inst.source_curve_digest: raise ValueError("source curve digest does not match resolved instrument")
    if params.kappa_times: raise ValueError("piecewise kappa pricing is unsupported")
    if params.shift != 0.0: raise ValueError("shifted LGM pricing is unsupported")
    if params.scaling != 1.0: raise ValueError("scaled LGM pricing is unsupported")
    _validate_curve(inst,curve,projection_curve)
    if quadrature_order<32: raise ValueError("quadrature_order must be at least 32")
    context = _prepare_pricing_context(
        inst, asof, curve, params.kappa_values[0], projection_curve)
    low,tail_low=_price_details(
        inst,asof,curve,params.alpha_times,params.alpha_values,params.kappa_values[0],
        quadrature_order,projection_curve=projection_curve,context=context)
    high,tail_high=_price_details(
        inst,asof,curve,params.alpha_times,params.alpha_values,params.kappa_values[0],
        2*quadrature_order,projection_curve=projection_curve,context=context)
    qerr=abs(high-low);tail=max(tail_low,tail_high)
    if qerr>quadrature_tolerance: raise ArithmeticError(f"swaption quadrature did not converge: {qerr:g} > {quadrature_tolerance:g}")
    if tail>tail_tolerance: raise ArithmeticError(f"weighted discounted payoff tail bound too large: {tail:g} > {tail_tolerance:g}")
    return SwaptionPriceDiagnostics(high,qerr,tail,quadrature_order,2*quadrature_order)


def _validate_curve(inst: SwaptionInstrument, curve: DateDiscountCurve, projection_curve: DateDiscountCurve | None = None) -> None:
    if source_curve_digest(curve)!=inst.source_curve_digest:
        raise ValueError("source curve digest does not match resolved instrument")
    current=tuple(float(curve.discount_date(d)) for d in inst.curve_dates)
    if any(not isfinite(x) or x<=0 for x in current): raise ValueError("curve provenance discounts must be finite and positive")
    if any(abs(a-b)>1e-13*max(1.0,abs(b)) for a,b in zip(current,inst.curve_discounts)):
        raise ValueError("curve discount data does not match resolved instrument provenance")
    if (projection_curve is None) != (inst.projection_curve_digest is None):
        raise ValueError("projection curve presence differs from resolved instrument")
    if projection_curve is not None:
        if (projection_curve.reference_date!=inst.asof or canonical_day_counter(projection_curve.day_counter)!=canonical_day_counter(curve.day_counter)
                or source_curve_digest(projection_curve)!=inst.projection_curve_digest):
            raise ValueError("projection curve source or clock differs from resolved instrument")
        projection_values=tuple(float(projection_curve.discount_date(d)) for d in inst.curve_dates)
        if any(abs(a-b)>1e-13*max(1.0,abs(b)) for a,b in zip(projection_values,inst.projection_discounts)):
            raise ValueError("projection curve discount data differs from resolved instrument")
