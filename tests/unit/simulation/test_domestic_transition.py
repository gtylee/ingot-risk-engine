from datetime import date
from math import exp, log

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.lgm_coordinates import (
    centered_mean, effective_alpha, from_hull_white, loading_derivative,
    to_hull_white,
)
from ingot.simulation.gaussian_integrals import (
    exponential_moment, primitive_integral, primitive_product_integral, psd_factor,
)
from ingot.simulation.domestic_transition import (
    DomesticGaussianSpec, domestic_transition, innovation_cross_covariance,
)


def curve(rate):
    asof = date(2026, 3, 11)
    return ContinuousCurveView(asof, "ACT/365F", "FlatForward", 5.0,
                               f"analytic-flat-{rate}",
                               lambda d: (d-asof).days/365.0,
                               lambda t: exp(-rate*t),
                               ((0.,1.), (5.,exp(-5*rate))))


def model():
    domestic = LGMParams((.35,1.1),(.012,.018,.009),(.7,),(.03,.08),
                         shift=.2,scaling=1.3)
    foreign = LGMParams((.55,1.4),(.016,.011,.02),(.25,1.2),(.06,.015,.04),
                        shift=-.1,scaling=.8)
    corr=((1.,.35,-.2),(.35,1.,.4),(-.2,.4,1.))
    return DomesticGaussianSpec(domestic,foreign,curve(.025),curve(.017),
                                (.45,.95),(.12,.18,.09),corr)


def independent_integral(fn, edges, order=240):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = None
    for left,right in zip(edges,edges[1:]):
        values = [fn(float(u)) for u in (left+right)/2+(right-left)*nodes/2]
        subtotal = (right-left)/2*np.tensordot(weights,np.asarray(values),axes=(0,0))
        total = subtotal if total is None else total + subtotal
    return total


def edges(spec, a, b):
    return sorted({a,b,*[k for p in (spec.domestic,spec.foreign)
                         for k in (*p.alpha_times,*p.kappa_times) if a<k<b],
                   *[k for k in spec.fx_times if a<k<b]})


def reference_kernel(spec, u, end):
    d,f=LGM1F(spec.domestic),LGM1F(spec.foreign)
    ad=spec.domestic.alpha_values[np.searchsorted(spec.domestic.alpha_times,u,side="right")]/spec.domestic.scaling
    af=spec.foreign.alpha_values[np.searchsorted(spec.foreign.alpha_times,u,side="right")]/spec.foreign.scaling
    v=spec.fx_values[np.searchsorted(spec.fx_times,u,side="right")]
    return np.array(((ad,0,0),(0,af,0),
                     (ad*(d.H(end)-d.H(u)),0,0),
                     (0,af*(f.H(end)-f.H(u)),0),(0,0,v)))


def test_loading_and_hull_white_coordinates_on_non_aligned_knots():
    spec=model()
    for params in (spec.domestic,spec.foreign):
        lgm=LGM1F(params)
        for t in (.17,.42,.89,1.65):
            eps=1e-6
            assert loading_derivative(params,t)==pytest.approx((lgm.H(t+eps)-lgm.H(t-eps))/(2*eps),rel=2e-9)
            assert effective_alpha(params,t)**2==pytest.approx((lgm.zeta(t+eps)-lgm.zeta(t-eps))/(2*eps),rel=2e-9)
            state=.013
            hw=to_hull_white(params,t,state)
            assert from_hull_white(params,t,hw.state)==pytest.approx(state,abs=1e-15)
            assert hw.sigma==pytest.approx(hw.loading*effective_alpha(params,t),abs=1e-15)
            assert hw.centered_state==pytest.approx(hw.state-hw.mean,abs=1e-15)
            knots=sorted({0.,t,*[k for k in (*params.alpha_times,*params.kappa_times) if k<t]})
            reference=loading_derivative(params,t)*independent_integral(
                lambda u:loading_derivative(params,u)*lgm.zeta(u),knots,96)
            assert centered_mean(params,t)==pytest.approx(reference,rel=1e-11,abs=1e-14)


def test_stable_exponential_integrals_against_independent_quadrature():
    for ka,kb,width in ((0.,0.,.7),(.03,.08,1.2),(1e-12,-1e-12,2.),(.3,-.3,1.7),(.00001,.8,.9)):
        nodes,weights=np.polynomial.legendre.leggauss(256)
        u=width*(nodes+1)/2
        f=lambda k: u if k==0 else -np.expm1(-k*u)/k
        expected0=width/2*float(np.dot(weights,np.exp(-ka*u)))
        expected1=width/2*float(np.dot(weights,f(ka)))
        expected2=width/2*float(np.dot(weights,f(ka)*f(kb)))
        assert exponential_moment(ka,width)==pytest.approx(expected0,rel=1e-12,abs=1e-14)
        assert primitive_integral(ka,width)==pytest.approx(expected1,rel=1e-12,abs=1e-14)
        assert primitive_product_integral(ka,kb,width)==pytest.approx(expected2,rel=1e-11,abs=1e-13)


def test_exact_joint_covariance_means_and_semigroup():
    spec=model(); a,b,c=.17,.83,1.65
    x=(.012,-.007)
    result=domestic_transition(spec,a,c,*x)
    R=np.asarray(spec.correlation)
    reference=independent_integral(lambda u:reference_kernel(spec,u,c)@R@reference_kernel(spec,u,c).T,
                                   edges(spec,a,c))
    Q=np.asarray(result.covariance)
    assert np.allclose(Q,reference,rtol=1e-11,atol=2e-14)
    d,f=LGM1F(spec.domestic),LGM1F(spec.foreign)
    drift_d=independent_integral(lambda u:d.H(u)*effective_alpha(spec.domestic,u)**2,edges(spec,a,c))
    drift_f=independent_integral(lambda u:f.H(u)*effective_alpha(spec.foreign,u)**2
                                 +R[1,2]*effective_alpha(spec.foreign,u)*spec.fx_values[np.searchsorted(spec.fx_times,u,side="right")],edges(spec,a,c))
    assert result.mean[0]==pytest.approx(x[0]-drift_d,abs=2e-14)
    assert result.mean[1]==pytest.approx(x[1]-drift_f,abs=2e-14)
    first=domestic_transition(spec,a,b,*x)
    second=domestic_transition(spec,b,c,0.,0.)
    A=np.eye(5);A[2,0]=d.H(c)-d.H(b);A[3,1]=f.H(c)-f.H(b)
    assert np.allclose(np.asarray(result.mean),A@first.mean+second.mean,rtol=1e-11,atol=2e-14)
    assert np.allclose(Q,A@np.asarray(first.covariance)@A.T+np.asarray(second.covariance),rtol=1e-11,atol=2e-14)
    assert np.array_equal(np.asarray(innovation_cross_covariance(spec,.1,.4,.5,.8)),np.zeros((5,5)))


def test_domestic_and_converted_foreign_martingales():
    spec=model();a,b,T=.17,1.65,2.3;xd,xf=.012,-.007
    result=domestic_transition(spec,a,b,xd,xf)
    Q=np.asarray(result.covariance);mean=np.asarray(result.mean)
    d,f=LGM1F(spec.domestic),LGM1F(spec.foreign)
    def bond_log(model,curve,t,maturity,state):
        return (log(curve.discount(maturity)/curve.discount(t))
                -(model.H(maturity)-model.H(t))*state
                -.5*(model.H(maturity)**2-model.H(t)**2)*model.zeta(t))
    def mgf(weights,constant):
        return constant+weights@mean+.5*weights@Q@weights
    wd=np.array((-(d.H(T)-d.H(b)),0.,-1.,0.,0.))
    domestic=mgf(wd,bond_log(d,spec.domestic_curve,b,T,0.))
    assert domestic==pytest.approx(bond_log(d,spec.domestic_curve,a,T,xd),abs=1e-10)
    wf=np.array((0.,-(f.H(T)-f.H(b)),0.,-1.,1.))
    foreign=mgf(wf,bond_log(f,spec.foreign_curve,b,T,0.)-.5*Q[4,4])
    assert foreign==pytest.approx(bond_log(f,spec.foreign_curve,a,T,xf),abs=1e-10)
    wx=np.array((0.,0.,0.,0.,1.))
    assert mgf(wx,-.5*Q[4,4])==pytest.approx(0.,abs=1e-12)


def test_zero_volatility_and_singular_rank_without_jitter():
    zero=LGMParams.constant(0.,.03)
    spec=DomesticGaussianSpec(zero,zero,curve(.025),curve(.017),(),(0.,),
                              ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))
    result=domestic_transition(spec,.2,1.3,.01,-.02)
    assert np.array_equal(np.asarray(result.covariance),np.zeros((5,5)))
    assert result.rank_factor().shape==(5,0)
    assert result.mean[:2]==(.01,-.02)
    single=DomesticGaussianSpec(zero,zero,curve(.025),curve(.017),(),(.12,),
                                ((1.,1.,1.),(1.,1.,1.),(1.,1.,1.)))
    one=domestic_transition(single,.2,1.3,0.,0.)
    factor=one.rank_factor()
    assert factor.shape==(5,1)
    assert np.allclose(factor@factor.T,one.covariance,atol=1e-15)
    with pytest.raises(ValueError,match="positive semidefinite"):
        psd_factor(np.array(((1.,2.),(2.,1.))))


def test_integral_memo_exact_across_parameters_expiries_intervals_and_market_curves():
    from dataclasses import replace
    from ingot.simulation.domestic_transition import GaussianRateIntegralMemo

    spec = model()
    memo = GaussianRateIntegralMemo()
    # Exercise both unequal innovation end points, FX and correlation changes,
    # and market/IR changes. The same memo may reuse only unaffected integrals.
    variants = [
        spec,
        replace(spec, domestic=replace(spec.domestic, kappa_values=(.021, .08))),
        replace(spec, foreign=replace(spec.foreign, shift=.4, scaling=1.1)),
        replace(spec, fx_values=(.2, .03, .25),
                correlation=((1.,.1,0.),(.1,1.,.15),(0.,.15,1.))),
        replace(spec, domestic_curve=curve(.041)),
    ]
    for variant in variants:
        for a, b, c, d in ((.17, .83, .27, 1.65), (.2, 1.2, .12, 1.7),
                           (0., 1.8, 0., 1.8), (0., .35, .55, .9)):
            assert innovation_cross_covariance(variant, a, b, c, d, integral_memo=memo) == (
                innovation_cross_covariance(variant, a, b, c, d))
        assert domestic_transition(variant, .17, 1.65, .03, -.01, integral_memo=memo) == (
            domestic_transition(variant, .17, 1.65, .03, -.01))


def test_covariance_matrix_preserves_scalar_order_and_separate_clocks():
    from dataclasses import replace
    from ingot.simulation import domestic_transition as dt

    original = model()
    memo = dt.GaussianRateIntegralMemo()
    changed = replace(original, foreign=replace(original.foreign, shift=.08, scaling=.93),
                      fx_values=(.09, .07, .15), correlation=((1., -.1, .2),
                                                             (-.1, 1., .3), (.2, .3, 1.)))
    for spec in (original, changed, original):
        drivers = (0, 1, 0, 1, 2)
        params = (spec.domestic, spec.foreign)
        scalar = np.zeros((5, 5))
        points = edges(spec, .21, 1.37)
        for left, right in zip(points, points[1:]):
            width = right - left
            ad, af = (effective_alpha(p, left) for p in params)
            vol = (ad, af, ad, af, dt.piecewise_value(spec.fx_times, spec.fx_values, left))
            for i, a in enumerate(drivers):
                for j, b in enumerate(drivers):
                    if i in (2, 3) and j in (2, 3):
                        term = dt._dd_integral(params[a], 1.37, params[b], 1.65, left, width)
                    elif i in (2, 3):
                        term = dt._d_integral(params[a], 1.37, left, width)
                    elif j in (2, 3):
                        term = dt._d_integral(params[b], 1.65, left, width)
                    else:
                        term = width
                    scalar[i, j] += spec.correlation[a][b] * vol[i] * vol[j] * term
        actual = innovation_cross_covariance(spec, .12, 1.37, .21, 1.65, integral_memo=memo)
        assert np.asarray(actual).tobytes() == scalar.tobytes()
        args = (spec, .12, 1.37, .01, -.01)
        assert domestic_transition(*args, integral_memo=memo) == domestic_transition(*args)
    assert memo.drift.cache_info().hits > 0
