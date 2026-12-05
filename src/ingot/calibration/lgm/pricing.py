"""Gaussian LGM swaption valuation and resolved-curve validation."""
from __future__ import annotations

from datetime import date
from math import erfc, exp, isfinite, pi, sqrt

import numpy as np

from ingot.calibration.lgm.swaption import DateDiscountCurve, source_curve_digest
from ingot.calibration.lgm.types import SwaptionInstrument, SwaptionPriceDiagnostics
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation import LGM1F, LGMParams

def _price_details(inst: SwaptionInstrument, asof: date, curve: DateDiscountCurve, alpha_times: tuple[float, ...], alpha_values: tuple[float, ...], kappa: float, order: int, tail_cutoff: float = 10.0, projection_curve: DateDiscountCurve | None = None) -> tuple[float,float]:
    model = LGM1F(LGMParams(alpha_times=alpha_times,alpha_values=alpha_values,kappa_times=(),kappa_values=(kappa,),
                            model_reference_date=asof,model_day_counter=inst.convention.model_day_count,
                            provenance="manual-calibration-price"))
    t = inst.expiry_time
    zeta = model.zeta(t)
    h_t = model.H(t)
    # Models accept date discounting; the time-zero numeraire is normalized at P(0,T).
    p_exp = curve.discount_date(inst.quote.expiry)
    def bond(maturity: date, x):
        pm = curve.discount_date(maturity)
        basis=360.0 if inst.convention.model_day_count.upper() == "ACT/360" else 365.0
        hm = model.H((maturity-asof).days/basis)
        return pm/p_exp * np.exp(-(hm-h_t)*x - 0.5*(hm*hm-h_t*h_t)*zeta)
    def projection_ratio(value_date: date, maturity_date: date) -> float:
        if projection_curve is None: return 1.0
        return (projection_curve.discount_date(value_date)/projection_curve.discount_date(maturity_date)
                * curve.discount_date(maturity_date)/curve.discount_date(value_date))
    basis=360.0 if inst.convention.model_day_count.upper()=="ACT/360" else 365.0
    def fixing_convexity(coupon) -> float:
        """Exercise-conditional value of a fixing made after exercise."""
        fixing_time=(coupon.fixing_date-asof).days/basis
        if fixing_time < t-1e-14: raise ValueError("floating fixing precedes swaption exercise")
        variance=max(0.0,model.zeta(fixing_time)-zeta)
        h_value=model.H((coupon.value_date-asof).days/basis)
        maturity_date=(coupon.accrual_end if inst.convention.coupon_projection=="at_par"
                       else coupon.index_maturity_date)
        h_maturity=model.H((maturity_date-asof).days/basis)
        h_payment=model.H((coupon.payment_date-asof).days/basis)
        return exp((h_maturity-h_value)*(h_maturity-h_payment)*variance)
    def signed_z(z):
        x = sqrt(zeta)*z
        annuity = sum(a*bond(p, x) for a,p in zip(inst.schedule.accrual_fractions, inst.schedule.payment_dates))
        floating=0.0
        for coupon in inst.floating_schedule:
            # Euribor fixing forecast uses its value and index maturity dates.
            # Apply that fixing over the coupon's contractual accrual period.
            value=bond(coupon.value_date,x)
            maturity_date=(coupon.accrual_end if inst.convention.coupon_projection=="at_par"
                           else coupon.index_maturity_date)
            maturity=bond(maturity_date,x)
            payment=bond(coupon.payment_date,x)
            accrual=(coupon.coupon_accrual if inst.convention.coupon_projection=="at_par"
                     else coupon.index_accrual)
            forward=(projection_ratio(coupon.value_date,maturity_date)*fixing_convexity(coupon)*value/maturity-1.0)/accrual
            floating+=(forward*coupon.coupon_accrual+coupon.spread*coupon.coupon_accrual)*payment
        return floating-inst.quote.strike*annuity
    def payoff_z(z):
        x=sqrt(zeta)*z
        payer_value=signed_z(z)
        payoff=max(payer_value if inst.quote.payer else -payer_value,0.0)
        return payoff*p_exp*exp(-h_t*x-0.5*h_t*h_t*zeta)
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
        nodes, weights=np.polynomial.legendre.leggauss(order)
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
    for coupon in inst.floating_schedule:
        h_value=model.H((coupon.value_date-asof).days/basis)
        maturity_date=(coupon.accrual_end if inst.convention.coupon_projection=="at_par"
                       else coupon.index_maturity_date)
        h_maturity=model.H((maturity_date-asof).days/basis)
        h_payment=model.H((coupon.payment_date-asof).days/basis)
        p_value=curve.discount_date(coupon.value_date)
        p_maturity=curve.discount_date(maturity_date)
        p_payment=curve.discount_date(coupon.payment_date)
        coupon_scale=(1.0 if inst.convention.coupon_projection=="at_par"
                      else coupon.coupon_accrual/coupon.index_accrual)
        ratio_coefficient=(coupon_scale*projection_ratio(coupon.value_date,maturity_date)
                           *fixing_convexity(coupon)*p_value*p_payment/p_maturity)
        add_tail_bound(ratio_coefficient,h_value-h_maturity+h_payment,h_value*h_value-h_maturity*h_maturity+h_payment*h_payment)
        add_tail_bound(-coupon_scale*p_payment,h_payment,h_payment*h_payment)
        if coupon.spread:
            add_tail_bound(coupon.spread*coupon.coupon_accrual*p_payment,h_payment,h_payment*h_payment)
    for accrual,pay in zip(inst.schedule.accrual_fractions,inst.schedule.payment_dates):
        h=model.H((pay-asof).days/basis)
        add_tail_bound(-inst.quote.strike*accrual*curve.discount_date(pay),h,h*h)
    return price,tail_bound


def _price(inst: SwaptionInstrument, asof: date, curve: DateDiscountCurve, alpha_times: tuple[float, ...], alpha_values: tuple[float, ...], kappa: float, order: int, projection_curve: DateDiscountCurve | None = None) -> float:
    return _price_details(inst,asof,curve,alpha_times,alpha_values,kappa,order,projection_curve=projection_curve)[0]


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
    low,tail_low=_price_details(inst,asof,curve,params.alpha_times,params.alpha_values,params.kappa_values[0],quadrature_order,projection_curve=projection_curve)
    high,tail_high=_price_details(inst,asof,curve,params.alpha_times,params.alpha_values,params.kappa_values[0],2*quadrature_order,projection_curve=projection_curve)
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
