"""One-factor Gaussian LGM physical swaption calibration by price bootstrap."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import erfc, exp, isfinite, pi, sqrt

import numpy as np

from ingot.calibration.types import CalibrationResult, LGMCalibrationSpec, SwaptionInstrument, SwaptionPriceDiagnostics
from ingot.calibration.swaption import DateDiscountCurve, normal_vol_from_price, source_curve_digest
from ingot.simulation import LGM1F, LGMParams
from ingot.scenario_identity import canonical_day_counter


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


def calibrate_lgm(instruments: tuple[SwaptionInstrument, ...] | list[SwaptionInstrument], spec: LGMCalibrationSpec, curve: DateDiscountCurve, *, projection_curve: DateDiscountCurve | None = None) -> CalibrationResult:
    """Bootstrap resolved instruments; contractual conventions are never defaulted or rebuilt."""
    instruments = tuple(instruments)
    if not instruments: raise ValueError("at least one resolved calibration instrument is required")
    if any(not isinstance(x,SwaptionInstrument) for x in instruments): raise TypeError("calibrate_lgm requires resolved SwaptionInstrument values")
    ids = [i.quote.quote_id for i in instruments]
    if len(ids) != len(set(ids)): raise ValueError("duplicate calibration quote ids")
    if any(i.quote.settlement != "physical" for i in instruments): raise ValueError("only physical settlement is supported")
    if any(i.convention.settlement != "physical" for i in instruments): raise ValueError("only physical settlement is supported")
    if any(i.asof != spec.asof for i in instruments): raise ValueError("resolved instrument asof does not match calibration spec")
    if any(i.convention.model_day_count != spec.model_day_counter for i in instruments): raise ValueError("basket instruments must use the single declared model day counter")
    if any(i.source_curve_digest != spec.source_curve_digest for i in instruments): raise ValueError("basket source curve digest does not match calibration spec")
    if source_curve_digest(curve)!=spec.source_curve_digest: raise ValueError("calibration source curve digest does not match supplied curve")
    if (projection_curve is None) != (spec.projection_curve_digest is None): raise ValueError("calibration projection curve presence differs from spec")
    if projection_curve is not None and source_curve_digest(projection_curve)!=spec.projection_curve_digest: raise ValueError("calibration projection curve digest differs from spec")
    if curve.reference_date!=spec.asof: raise ValueError("calibration reference date does not match source curve")
    for inst in instruments: _validate_curve(inst,curve,projection_curve)
    if any(i.quote.strike != i.forward and i.convention.smile_policy != "flat_normal" for i in instruments): raise ValueError("off-ATM quote requires explicit flat_normal smile policy")
    instruments = tuple(sorted(instruments,key=lambda i:i.quote.expiry))
    if any(i.quote.expiry < spec.asof for i in instruments): raise ValueError("expired calibration instrument")
    times = tuple(i.expiry_time for i in instruments)
    if any(t <= 0 for t in times) or any(b <= a for a,b in zip(times,times[1:])): raise ValueError("expiry times must be positive and unique")
    alpha_times: list[float] = []
    alpha_values: list[float] = []
    for i, inst in enumerate(instruments):
        target = inst.target_price
        # The current interval is [previous expiry, current expiry); subsequent alpha is zero.
        def fitted(alpha):
            vals = tuple(alpha_values + [float(alpha)])
            knots = tuple(alpha_times)
            return _price(inst, spec.asof, curve, knots, vals, spec.kappa, spec.quadrature_order,projection_curve)
        lo, hi = 0.0, spec.max_alpha
        flo, fhi = fitted(lo)-target, fitted(hi)-target
        if flo > 1e-12 or fhi < -1e-12: raise ValueError(f"quote {inst.quote.quote_id!r} alpha root is unbracketed")
        for _ in range(spec.bracket_steps):
            mid=(lo+hi)/2
            if fitted(mid) < target: lo=mid
            else: hi=mid
        alpha_values.append((lo+hi)/2)
        alpha_times.append(inst.expiry_time)
    # Later fixings depend on zeta(F)-zeta(T), hence an early swaption depends
    # on later alpha buckets. The bracket bootstrap supplies a bounded initial
    # point; refine the coupled basket with the complete schedule.
    knots=tuple(alpha_times[:-1])
    def basket_prices(values):
        schedule=tuple(float(v) for v in values)
        return np.asarray([_price(inst,spec.asof,curve,knots,schedule,spec.kappa,
                                  spec.quadrature_order,projection_curve)
                           for inst in instruments])
    values=np.asarray(alpha_values,dtype=float)
    targets=np.asarray([inst.target_price for inst in instruments])
    for _ in range(min(12,spec.bracket_steps//4) if spec.bracket_steps>=32 else 0):
        residual=basket_prices(values)-targets
        if np.max(np.abs(residual))<1e-11: break
        jacobian=np.empty((len(values),len(values)))
        for j in range(len(values)):
            bumped=values.copy()
            bump=min(max(1e-6,1e-3*values[j]),(spec.max_alpha-values[j])/2)
            if bump<=0: break
            bumped[j]+=bump
            jacobian[:,j]=(basket_prices(bumped)-basket_prices(values))/bump
        else:
            step=np.linalg.lstsq(jacobian,-residual,rcond=None)[0]
            accepted=False
            for fraction in (1.,.5,.25,.125,.0625):
                candidate=values+fraction*step
                if (np.all(candidate>=0) and np.all(candidate<=spec.max_alpha)
                        and np.max(np.abs(basket_prices(candidate)-targets))<np.max(np.abs(residual))):
                    values=candidate;accepted=True;break
            if accepted: continue
        break
    alpha_values=list(map(float,values))
    # Last alpha value is an extrapolation beyond the final calibration expiry.
    params = LGMParams(alpha_times=tuple(alpha_times[:-1]),alpha_values=tuple(alpha_values),kappa_times=(),kappa_values=(spec.kappa,),
                       shift=0.0,scaling=1.0,model_reference_date=spec.asof,
                       model_day_counter=spec.model_day_counter,provenance="manual-calibration-fit")
    low=[]; high=[]; tails=[]
    for inst in instruments:
        p1,t1=_price_details(inst,spec.asof,curve,params.alpha_times,params.alpha_values,spec.kappa,spec.quadrature_order,projection_curve=projection_curve)
        p2,t2=_price_details(inst,spec.asof,curve,params.alpha_times,params.alpha_values,spec.kappa,2*spec.quadrature_order,projection_curve=projection_curve)
        low.append(p1); high.append(p2); tails.append(max(t1,t2))
    model_prices=tuple(high)
    residuals = tuple(m-i.target_price for m,i in zip(model_prices,instruments))
    iv_res=[]
    for model_price,inst in zip(model_prices,instruments):
        quote=inst.quote
        vega=inst.annuity*sqrt(inst.quote_expiry_time)/(sqrt(2*pi))*exp(-0.5*((inst.forward-quote.strike)/(quote.normal_volatility*sqrt(inst.quote_expiry_time)))**2) if quote.normal_volatility>0 and inst.quote_expiry_time>0 else 0.0
        if vega<=1.0e-10: iv_res.append(None)
        else: iv_res.append(normal_vol_from_price(model_price,inst.forward,quote.strike,inst.quote_expiry_time,inst.annuity,quote.payer)-quote.normal_volatility)
    iv_res=tuple(iv_res)
    qerr=tuple(abs(h-l) for h,l in zip(high,low))
    success=all(abs(r)<=spec.price_atol+spec.price_rtol*abs(inst.target_price) for r,inst in zip(residuals,instruments)) and all(e<=spec.quadrature_tolerance for e in qerr) and all(t<=spec.tail_tolerance for t in tails) and all(v is None or abs(v)<=spec.implied_vol_tolerance for v in iv_res)
    failures=[]
    if any(abs(r)>spec.price_atol+spec.price_rtol*abs(inst.target_price) for r,inst in zip(residuals,instruments)): failures.append("price residual tolerance exceeded")
    if any(e>spec.quadrature_tolerance for e in qerr): failures.append("quadrature convergence tolerance exceeded")
    if any(t>spec.tail_tolerance for t in tails): failures.append("discounted payoff tail bound exceeded")
    if any(v is not None and abs(v)>spec.implied_vol_tolerance for v in iv_res): failures.append("implied normal volatility residual exceeded")
    quote_digest=sha256(repr(tuple((i.quote,i.convention,i.schedule,i.floating_schedule) for i in instruments)).encode("utf-8")).hexdigest()
    status="converged" if success else "; ".join(failures)
    provenance=("INGOT analytic Gaussian quadrature; resolved dated instruments; normal-price targets; "
                f"source_curve_sha256={spec.source_curve_digest};projection_curve_sha256={spec.projection_curve_digest or 'single-curve'};quote_sha256={quote_digest}")
    calibration_digest=sha256(repr((spec,quote_digest,params.alpha_times,params.alpha_values,model_prices,residuals,status)).encode("utf-8")).hexdigest()
    return CalibrationResult(alpha_times=params.alpha_times,alpha_values=params.alpha_values,kappa=spec.kappa,
                             model_reference_date=spec.asof,model_day_counter=spec.model_day_counter,
                             source_curve_digest=spec.source_curve_digest,quote_digest=quote_digest,
                             calibration_digest=calibration_digest,instruments=instruments,model_prices=model_prices,
                             price_residuals=residuals,implied_vol_residuals=iv_res,quadrature_errors=qerr,
                             tail_bounds=tuple(tails),success=success,status=status,
                             provenance=f"{provenance};calibration_sha256={calibration_digest}",
                             projection_curve_digest=spec.projection_curve_digest)
