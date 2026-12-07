"""Bounded alpha bootstrap for resolved LGM swaption instruments."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import exp, isfinite, pi, sqrt
from typing import Mapping

import numpy as np

from ingot.calibration.lgm.pricing import (
    _prepare_pricing_context, _price, _price_details, _validate_curve,
)
from ingot.calibration.lgm.swaption import (
    DateDiscountCurve, normal_vol_from_price, source_curve_digest,
)
from ingot.calibration.lgm.types import (
    CalibrationResult, LGMCalibrationSpec, SwaptionInstrument,
)
from ingot.simulation import LGMParams
from ingot.scenario_identity import canonical_day_counter

def calibrate_lgm(
    instruments: tuple[SwaptionInstrument, ...] | list[SwaptionInstrument],
    spec: LGMCalibrationSpec,
    curve: DateDiscountCurve,
    *,
    projection_curve: DateDiscountCurve | None = None,
    projection_curves: Mapping[str, DateDiscountCurve] | None = None,
) -> CalibrationResult:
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
    if projection_curve is not None and projection_curves is not None:
        raise ValueError("supply one projection curve or a per-source projection curve mapping")
    if projection_curves is None:
        if (projection_curve is None) != (spec.projection_curve_digest is None): raise ValueError("calibration projection curve presence differs from spec")
        if projection_curve is not None and source_curve_digest(projection_curve)!=spec.projection_curve_digest: raise ValueError("calibration projection curve digest differs from spec")
        def projection_for(_instrument: SwaptionInstrument) -> DateDiscountCurve | None:
            return projection_curve
        projection_curve_digests: tuple[str, ...] = ()
    else:
        if spec.projection_curve_digest is not None:
            raise ValueError("per-instrument projections cannot use the single-curve digest field")
        resolved_projection_curves = dict(projection_curves)
        if not resolved_projection_curves or any(not isinstance(key, str) or len(key) != 64
                                                 for key in resolved_projection_curves):
            raise ValueError("per-instrument projection curves require a nonempty SHA-256 mapping")
        if any(source_curve_digest(value) != key
               for key, value in resolved_projection_curves.items()):
            raise ValueError("per-instrument projection curve mapping key differs from its source digest")
        instrument_projection_digests = {item.projection_curve_digest for item in instruments}
        if None in instrument_projection_digests or instrument_projection_digests != set(resolved_projection_curves):
            raise ValueError("projection curve mapping must cover exactly the resolved instrument curves")
        if any(value.reference_date != spec.asof
               or canonical_day_counter(value.day_counter) != canonical_day_counter(curve.day_counter)
               for value in resolved_projection_curves.values()):
            raise ValueError("per-instrument projection curves must share the source reference date and clock")
        def projection_for(instrument: SwaptionInstrument) -> DateDiscountCurve:
            return resolved_projection_curves[instrument.projection_curve_digest]
        projection_curve_digests = tuple(sorted(resolved_projection_curves))
    if curve.reference_date!=spec.asof: raise ValueError("calibration reference date does not match source curve")
    for inst in instruments: _validate_curve(inst,curve,projection_for(inst))
    if any(i.quote.strike != i.forward and i.convention.smile_policy != "flat_normal" for i in instruments): raise ValueError("off-ATM quote requires explicit flat_normal smile policy")
    instruments = tuple(sorted(instruments,key=lambda i:i.quote.expiry))
    if any(i.quote.expiry < spec.asof for i in instruments): raise ValueError("expired calibration instrument")
    times = tuple(i.expiry_time for i in instruments)
    if any(t <= 0 for t in times) or any(b <= a for a,b in zip(times,times[1:])): raise ValueError("expiry times must be positive and unique")
    pricing_contexts = tuple(
        _prepare_pricing_context(inst, spec.asof, curve, spec.kappa, projection_for(inst))
        for inst in instruments
    )
    alpha_times: list[float] = []
    alpha_values: list[float] = []
    for i, (inst, context) in enumerate(zip(instruments, pricing_contexts)):
        target = inst.target_price
        # The current interval is [previous expiry, current expiry); subsequent alpha is zero.
        def fitted(alpha):
            vals = tuple(alpha_values + [float(alpha)])
            knots = tuple(alpha_times)
            return _price(inst, spec.asof, curve, knots, vals, spec.kappa,
                          spec.quadrature_order,projection_for(inst),context)
        lo, hi = 0.0, spec.max_alpha
        flo = fitted(lo)-target
        try:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                fhi = fitted(hi)-target
        except (ArithmeticError, FloatingPointError, OverflowError, ZeroDivisionError):
            fhi = None
        if fhi is None or fhi < 0.0:
            # Keep the established max-alpha bracket untouched when it works.
            # Some long-dated baskets have a numerically unsupported or
            # non-monotone far tail, so search upward from a small finite alpha
            # and bracket the first target crossing instead of assuming the
            # configured maximum is a usable endpoint.
            search_hi = min(hi, max(1e-6, hi / 1024.0))
            previous_alpha, previous_value = 0.0, flo
            found = False
            for _ in range(24):
                try:
                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                        candidate_value = fitted(search_hi)-target
                except (ArithmeticError, FloatingPointError, OverflowError, ZeroDivisionError):
                    break
                if candidate_value >= 0.0:
                    lo, flo = previous_alpha, previous_value
                    hi, fhi = search_hi, candidate_value
                    found = True
                    break
                previous_alpha, previous_value = search_hi, candidate_value
                if search_hi >= spec.max_alpha:
                    break
                search_hi = min(2.0 * search_hi, spec.max_alpha)
            if not found:
                raise ValueError(f"quote {inst.quote.quote_id!r} alpha root is unbracketed")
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
        return np.asarray([
            _price(inst,spec.asof,curve,knots,schedule,spec.kappa,
                   spec.quadrature_order,projection_for(inst),context)
            for inst, context in zip(instruments, pricing_contexts)
        ])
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
    for inst, context in zip(instruments, pricing_contexts):
        p1,t1=_price_details(inst,spec.asof,curve,params.alpha_times,params.alpha_values,
                             spec.kappa,spec.quadrature_order,
                             projection_curve=projection_for(inst),context=context)
        p2,t2=_price_details(inst,spec.asof,curve,params.alpha_times,params.alpha_values,
                             spec.kappa,2*spec.quadrature_order,
                             projection_curve=projection_for(inst),context=context)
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
    quote_payload = tuple((i.quote,i.convention,i.schedule,i.floating_schedule) for i in instruments)
    if projection_curves is not None:
        quote_payload = tuple((item, inst.source_curve_digest, inst.projection_curve_digest)
                              for item, inst in zip(quote_payload, instruments, strict=True))
    quote_digest=sha256(repr(quote_payload).encode("utf-8")).hexdigest()
    status="converged" if success else "; ".join(failures)
    provenance=("INGOT analytic Gaussian quadrature; resolved dated instruments; normal-price targets; "
                f"source_curve_sha256={spec.source_curve_digest};projection_curve_sha256={spec.projection_curve_digest or 'single-curve'};quote_sha256={quote_digest}")
    calibration_payload = (spec,quote_digest,params.alpha_times,params.alpha_values,model_prices,residuals,status)
    if projection_curves is not None:
        calibration_payload = (*calibration_payload, projection_curve_digests)
    calibration_digest=sha256(repr(calibration_payload).encode("utf-8")).hexdigest()
    projection_provenance = (f"projection_curve_sha256={spec.projection_curve_digest or 'single-curve'}"
                             if projection_curves is None else
                             f"projection_curve_sha256={','.join(projection_curve_digests)}")
    return CalibrationResult(alpha_times=params.alpha_times,alpha_values=params.alpha_values,kappa=spec.kappa,
                             model_reference_date=spec.asof,model_day_counter=spec.model_day_counter,
                             source_curve_digest=spec.source_curve_digest,quote_digest=quote_digest,
                             calibration_digest=calibration_digest,instruments=instruments,model_prices=model_prices,
                             price_residuals=residuals,implied_vol_residuals=iv_res,quadrature_errors=qerr,
                             tail_bounds=tuple(tails),success=success,status=status,
                             provenance=f"{provenance};{projection_provenance};calibration_sha256={calibration_digest}",
                             projection_curve_digest=spec.projection_curve_digest,
                             projection_curve_digests=projection_curve_digests)
