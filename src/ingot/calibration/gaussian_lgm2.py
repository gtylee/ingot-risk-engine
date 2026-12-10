"""Source-bound physical ATM swaption calibration of Gaussian piecewise vols."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from math import erfc, isfinite, pi, sqrt
from typing import Sequence

import numpy as np

from ingot.calibration.lgm.pricing import _validate_curve
from ingot.calibration.lgm.types import FloatingCoupon, SwaptionInstrument
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.market.native_scenario_curves import process_time
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.gaussian_lgm2 import GaussianLgm2, GaussianLgm2Parameters, GaussianVolatility


def _normal_cdf(x):
    # The analytic price remains available in ordinary NumPy/QuantLib
    # installations; SciPy is only an optional acceleration if installed.
    try:
        from scipy.special import ndtr
    except ImportError:
        a=np.asarray(x,dtype=float)
        return np.fromiter((.5*erfc(-float(v)/sqrt(2.)) for v in a.flat),
                           dtype=float,count=a.size).reshape(a.shape)
    return ndtr(x)


@lru_cache(maxsize=8)
def _normal_rule(order):
    x,w=np.polynomial.hermite.hermgauss(order)
    return x*sqrt(2.),w/sqrt(pi)


@dataclass(frozen=True,slots=True)
class _Term:
    coefficient:float
    linear:tuple[float,float]
    quadratic:tuple[tuple[float,float],tuple[float,float]]
    fixing_time:float|None=None
    convexity_left:tuple[float,float]=(0.,0.)
    convexity_right:tuple[float,float]=(0.,0.)


@dataclass(frozen=True,slots=True)
class GaussianSwaptionPayoff:
    """Exponential cashflow terms under the expiry-forward Gaussian measure."""
    instrument:SwaptionInstrument
    expiry:float
    expiry_discount:float
    terms:tuple[_Term,...]
    shape:tuple[float,float]
    clock:str


def prepare_gaussian_swaption(instrument,curve,parameters,*,projection_curve=None):
    """Use the existing source schedule, projection basis and checked curve digests.

    Floating payment convexity is exp[(Hm-Hv)' (Z_fix-Z_exp) (Hm-Hp)]
    rather than dropping the independent index maturity/payment dates.
    """
    if not isinstance(instrument,SwaptionInstrument):
        raise TypeError("typed resolved physical swaption instrument required")
    _validate_curve(instrument,curve,projection_curve)
    if parameters.asof!=instrument.asof or canonical_day_counter(
        instrument.convention.model_day_count)!=parameters.clock:
        raise ValueError("swaption expiry and model use different clocks")
    if any(not isinstance(c,FloatingCoupon) for c in instrument.floating_schedule):
        raise ValueError("Gaussian two-factor calibration currently supports term physical swaptions")
    model=GaussianLgm2(parameters)
    expiry=process_time(parameters.clock,parameters.asof,instrument.quote.expiry)
    ht=model.loading(expiry)
    pe=float(curve.discount_date(instrument.quote.expiry))
    def h(day):
        return model.loading(process_time(parameters.clock,parameters.asof,day))
    def p(day):
        return float(curve.discount_date(day))
    def pp(day):
        return p(day) if projection_curve is None else float(projection_curve.discount_date(day))
    def matrix(x):
        return np.outer(x,x)
    def term(coeff,linear,quadratic,**kwargs):
        return _Term(float(coeff),tuple(linear),tuple(map(tuple,quadratic)),**kwargs)
    terms=[]
    for pay,accrual in zip(instrument.schedule.payment_dates,instrument.schedule.accrual_fractions,strict=True):
        hp=h(pay)
        terms.append(term(-instrument.quote.strike*accrual*p(pay)/pe,
                          ht-hp,matrix(hp)-matrix(ht)))
    for c in instrument.floating_schedule:
        v,m,pay=c.value_date,c.projection_maturity_date,c.payment_date
        hv,hm,hp=h(v),h(m),h(pay)
        tfix=process_time(parameters.clock,parameters.asof,c.fixing_date)
        scale=c.coupon_accrual/c.projection_accrual
        terms.append(term(scale*p(pay)/pe*pp(v)/pp(m),ht-hp-hv+hm,
                         matrix(hp)-matrix(ht)+matrix(hv)-matrix(hm),
                         fixing_time=tfix,convexity_left=tuple(hm-hv),convexity_right=tuple(hm-hp)))
        terms.append(term((c.spread*c.coupon_accrual-scale)*p(pay)/pe,
                          ht-hp,matrix(hp)-matrix(ht)))
    if not instrument.quote.payer:
        terms=[replace(t,coefficient=-t.coefficient) for t in terms]
    return GaussianSwaptionPayoff(instrument,expiry,pe,tuple(terms),
        (parameters.mean_reversion_a,parameters.mean_reversion_b),parameters.clock)


def _conditional_expectation(coeff,beta,scan_points):
    """Analytic normal moments on sampled and bracketed exercise intervals.

    This allows multiple exercise boundaries; the outer normal quadrature
    and boundary grid are refined independently for acceptance diagnostics.
    """
    coeff=np.asarray(coeff,dtype=float)
    beta=np.asarray(beta,dtype=float)
    if np.max(abs(beta))==0:
        return np.maximum(coeff.sum(axis=1),0.)
    # The fixed 12σ scan is deliberately wide. On a standard swap there is
    # one root; detect non-monotone samples rather than assuming its sign.
    z=np.linspace(-12.,12.,scan_points)
    sample=coeff@np.exp(np.outer(beta,z))
    signs=sample>0
    changes=signs[:,1:]!=signs[:,:-1]
    counts=changes.sum(axis=1)
    weighted=coeff*np.exp(.5*beta*beta)[None,:]
    result=np.zeros(len(coeff))
    plain=counts==0
    result[plain]=np.where(signs[plain,0],weighted[plain].sum(axis=1),0.)
    one=np.flatnonzero(counts==1)
    if len(one):
        first=np.argmax(changes[one],axis=1)
        lo=z[first].copy();hi=z[first+1].copy()
        anchor=signs[one,first]; c=coeff[one]
        for _ in range(44):
            mid=(lo+hi)/2
            fm=np.sum(c*np.exp(mid[:,None]*beta),axis=1)>0
            same=fm==anchor
            lo=np.where(same,mid,lo);hi=np.where(same,hi,mid)
        boundary=(lo+hi)/2
        cdf=_normal_cdf(boundary[:,None]-beta)
        result[one]=np.sum(weighted[one]*np.where(anchor[:,None],cdf,1.-cdf),axis=1)
    for i in np.flatnonzero(counts>1):
        def f(x): return float(coeff[i]@np.exp(beta*x))
        roots=[]
        for j in np.flatnonzero(changes[i]):
            lo,hi=z[j],z[j+1];anchor=f(lo)>0
            for _ in range(44):
                mid=(lo+hi)/2
                if (f(mid)>0)==anchor: lo=mid
                else: hi=mid
            roots.append((lo+hi)/2)
        bounds=[-np.inf,*roots,np.inf]
        for j,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
            if bool(signs[i,0]) == (j%2==0):
                result[i]+=weighted[i]@(_normal_cdf(hi-beta)-_normal_cdf(lo-beta))
    if np.min(result)<-1e-10 or not np.isfinite(result).all():
        raise ArithmeticError("invalid conditional Gaussian swaption integral")
    return np.maximum(result,0.)


def price_gaussian_swaption(payoff:GaussianSwaptionPayoff,parameters:GaussianLgm2Parameters,*,order=32):
    if payoff.shape!=(parameters.mean_reversion_a,parameters.mean_reversion_b) or payoff.clock!=parameters.clock:
        raise ValueError("prepared swaption factor shape/clock differs")
    if payoff.instrument.asof!=parameters.asof or order<12:
        raise ValueError("swaption source reference date and quadrature order invalid")
    model=GaussianLgm2(parameters)
    mean,z=model.expiry_forward_distribution(payoff.expiry)
    linear=np.array([t.linear for t in payoff.terms])
    coeff=np.array([t.coefficient for t in payoff.terms])
    quadratic=np.array([t.quadratic for t in payoff.terms])
    exponent=linear@mean-.5*np.einsum("kij,ij->k",quadratic,z)
    for i,t in enumerate(payoff.terms):
        if t.fixing_time is not None:
            exponent[i]+=np.asarray(t.convexity_left)@model.covariance(payoff.expiry,t.fixing_time)@np.asarray(t.convexity_right)
    coeff*=np.exp(exponent)
    if z[1,1]<=1e-30:
        # The zero-second-vol case is an exact one-factor calibration.
        beta=linear[:,0]*sqrt(z[0,0])
        return payoff.expiry_discount*float(_conditional_expectation(coeff[None,:],beta,max(65,2*order+1))[0])
    sd2=sqrt(z[1,1]); loading=np.array((z[0,1]/sd2,sd2))
    residual=z[0,0]-loading[0]**2
    if residual<-1e-12*max(z[0,0],1e-300):
        raise ArithmeticError("swaption forward covariance is not PSD")
    beta=linear[:,0]*sqrt(max(0.,residual))
    nodes,weights=_normal_rule(order)
    conditioned=coeff[None,:]*np.exp(nodes[:,None]*(linear@loading)[None,:])
    integral=_conditional_expectation(conditioned,beta,max(65,2*order+1))
    return payoff.expiry_discount*float(weights@integral)


@dataclass(frozen=True,slots=True)
class GaussianCalibrationResult:
    parameters:GaussianLgm2Parameters
    source_curve_digest:str
    projection_curve_digest:str|None
    quote_digest:str
    quote_ids:tuple[str,...]
    target_prices:tuple[float,...]
    model_prices:tuple[float,...]
    implied_vol_errors_bp:tuple[float,...]
    quadrature_errors:tuple[float,...]
    jacobian_singular_values:tuple[float,...]
    data_rank:int
    fitted_parameter_count:int
    regularization:float
    success:bool
    status:str


def calibrate_gaussian_lgm2(instruments:Sequence[SwaptionInstrument],curve,initial:GaussianLgm2Parameters,
                            *,projection_curve=None,one_factor=False,regularization=0.002,order=24):
    """Fit log vol buckets to price errors scaled to ATM normal vols.

    Mean reversions and correlation are held fixed. The regularization is a
    first-difference penalty on log vol adjacent buckets, measured alongside
    (not substituted for) the data Jacobian. Rank-deficient sets fail closed.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError("Gaussian LGM calibration requires optional SciPy; install scipy>=1.10") from exc
    instruments=tuple(instruments)
    if not instruments or regularization<0 or not isfinite(regularization):
        raise ValueError("nonempty curve-bound instruments and nonnegative regularization required")
    if len({i.quote.quote_id for i in instruments})!=len(instruments):
        raise ValueError("calibration quote IDs must be unique")
    if any(abs(i.forward-i.quote.strike)>1e-10 or i.quote_expiry_time<=0 for i in instruments):
        raise ValueError("calibration requires strictly future ATM normal swaption quotes")
    if any(v<=0 for v in initial.volatility_a.values) or (
        not one_factor and any(v<=0 for v in initial.volatility_b.values)):
        raise ValueError("each calibrated volatility bucket needs a positive initial value")
    payoffs=tuple(prepare_gaussian_swaption(i,curve,initial,projection_curve=projection_curve) for i in instruments)
    na=len(initial.volatility_a.values);nb=0 if one_factor else len(initial.volatility_b.values)
    if len(instruments)<na+nb:
        raise ValueError("insufficient independent swaption targets for the volatility parameter count")
    expiries={p.expiry for p in payoffs}
    if len(expiries)<max(na,nb):
        raise ValueError("volatility bucket fit requires at least as many distinct expiries")
    if any(max(expiries)<=k for v in (initial.volatility_a,initial.volatility_b) for k in v.knots):
        raise ValueError("every calibrated volatility bucket needs future expiry coverage")
    if not one_factor and len({(i.quote.swap_end-i.quote.swap_start).days//180 for i in instruments})<2:
        raise ValueError("two-factor fit requires multiple swap tenors")
    targets=np.array([i.target_price for i in instruments])
    vegas=np.array([i.annuity*sqrt(i.quote_expiry_time/(2*pi)) for i in instruments])
    scale=vegas*1e-4  # one normal-vol bp, report residuals in understandable units.
    def params(logs):
        vols=np.exp(logs)
        return replace(initial,
            volatility_a=GaussianVolatility(initial.volatility_a.knots,tuple(vols[:na])),
            volatility_b=GaussianVolatility(initial.volatility_b.knots,
                        (0.,)*len(initial.volatility_b.values) if one_factor else tuple(vols[na:])))
    def prices(logs,n):
        p=params(logs)
        return np.array([price_gaussian_swaption(payoff,p,order=n) for payoff in payoffs])
    def residual(logs):
        errors=(prices(logs,order)-targets)/scale
        smooth=np.concatenate((np.diff(logs[:na]),np.diff(logs[na:])))
        return np.concatenate((errors,sqrt(regularization)*smooth))
    x0=np.log(initial.volatility_a.values+(() if one_factor else initial.volatility_b.values))
    fit=least_squares(residual,x0,bounds=(np.log(1e-6),np.log(.2)),max_nfev=150,
                      ftol=1e-9,xtol=1e-9,gtol=1e-9)
    model_prices=prices(fit.x,order*2); coarse=prices(fit.x,order)
    singular=np.linalg.svd(fit.jac[:len(instruments)],compute_uv=False)
    rank=int(np.sum(singular>max(singular[0]*1e-7,1e-10)))
    if rank!=na+nb:
        raise ValueError(f"swaption data Jacobian rank {rank} below {na+nb} fitted parameters")
    errors=(model_prices-targets)/scale
    quad=abs(model_prices-coarse)
    digest=sha256(repr(tuple(i.quote for i in instruments)).encode()).hexdigest()
    p=replace(params(fit.x),provenance=f"calibrated-normal-swaption:{digest}")
    ok=bool(fit.success and np.max(quad/scale)<.01)
    return GaussianCalibrationResult(p,source_curve_digest(curve),
        None if projection_curve is None else source_curve_digest(projection_curve),digest,
        tuple(i.quote.quote_id for i in instruments),tuple(targets),tuple(model_prices),
        tuple(errors),tuple(quad),tuple(singular),rank,na+nb,regularization,ok,fit.message)
