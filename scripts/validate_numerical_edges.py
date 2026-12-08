#!/usr/bin/env python3
"""Reproduce numerical edge failures outside the routine unit suite.

Run with ``PYTHONPATH=src python scripts/validate_numerical_edges.py --sweep``.
The command reports actual failures in JSON and exits 1, rather than hiding a
numerical failure behind xfail or silently accepting negative option prices.
This is not a native ORE end-to-end parity gate or a market-risk test.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from math import erfc, exp, pi, sqrt
from pathlib import Path

import numpy as np
import QuantLib as ql

from ingot.curve_views import ContinuousCurveView
from ingot.products.capfloor import bachelier_optionlet_unit_value
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec, FxLgmFactor, cross_asset_transition
from ingot.simulation.cross_asset_paths import (
    _factor_reconstructs_covariance, _native_ordered_covariance_factor,
    _ore_exact_covariance_factor, _python_ordered_covariance_factor,
)
from ingot.simulation.lgm import LGMParams


ASOF = date(2026,1,2)
CCYS = ("CHF", "JPY", "USD", "GBP", "EUR")
RATES = (-.012,-.003,0.,.01,-.01)
# This tests *reconstruction* of the supplied covariance, not whether two
# distinct process simulations have bitwise identical draws.
COV_TOL = 1e-12


def _model(alpha, sigma, kappa, corr):
    curves = tuple((code, ContinuousCurveView(ASOF,"ACT/365F","FlatForward",50.,
        f"stress:{code}",lambda d:(d-ASOF).days/365,lambda t,r=r:exp(-r*t),
        ((0.,1.),(50.,exp(-r*50.))))) for code,r in zip(CCYS,RATES,strict=True))
    params = tuple((code,LGMParams.constant(vol,mean_reversion,model_reference_date=ASOF,
        model_day_counter="ACT/365F",provenance="numerical-edge-stress"))
        for code,vol,mean_reversion in zip(CCYS,alpha,kappa,strict=True))
    factors = tuple(FxLgmFactor(code,CCYS[0],(),(vol,))
                    for code,vol in zip(CCYS[1:],sigma,strict=True))
    return CrossAssetLgmSpec(CCYS[0],CCYS,params,curves,factors,tuple(map(tuple,corr)),"LGM","ACT/365F")


def _native_factor(cov):
    matrix = ql.Matrix(*cov.shape)
    for i in range(cov.shape[0]):
        for j in range(cov.shape[1]):
            matrix[i][j] = float(cov[i,j])
    out = ql.pseudoSqrt(matrix, ql.SalvagingAlgorithm.NoAlgorithm)
    return np.array([[out[i][j] for j in range(cov.shape[1])] for i in range(cov.shape[0])])


def _relative_error(factor, cov):
    return float(np.max(abs(factor@factor.T-cov)) / max(np.max(abs(cov)),1e-300))


def _factor_case(label, alpha, sigma, kappa, signs, start, end, noise):
    corr = (1-noise)*np.outer(signs,signs)+noise*np.eye(len(signs))
    covariance = np.array(cross_asset_transition(_model(alpha,sigma,kappa,corr),start,end).covariance)
    try:
        native = _native_factor(covariance)
    except RuntimeError as exc:
        native_error = None
        native_variance = None
        native_rejection = str(exc)
    else:
        native_error = _relative_error(native,covariance)
        native_variance = native@native.T
        native_rejection = None
    original = _python_ordered_covariance_factor(covariance)
    original_valid = _factor_reconstructs_covariance(original,covariance)
    native_valid = native_variance is not None and _factor_reconstructs_covariance(native,covariance)
    try:
        ingot = _ore_exact_covariance_factor(covariance)
    except ValueError as exc:
        expected = (noise <= 1e-14 and not original_valid and not native_valid
                    and "ORE ordered covariance reconstruction failed" in str(exc))
        return dict(label=label, noise=noise, start=start,end=end,
                    status="REJECTED" if expected else "FAIL", error=str(exc),
                    ql_relative_error=native_error,ql_rejection=native_rejection)
    reconstructed = ingot@ingot.T
    expected_diag = np.diag(covariance)
    relative = _relative_error(ingot,covariance)
    worst = int(np.argmax(abs(np.diag(reconstructed)-expected_diag)))
    expected_factor = original if original_valid else native if native_valid else None
    preserved = expected_factor is not None and np.array_equal(ingot,expected_factor)
    return dict(label=label,noise=noise,start=start,end=end,
        status="PASS" if relative<=COV_TOL and preserved else "FAIL", ingot_relative_error=relative,
        factor_route="original" if original_valid else "verified_native_fallback",
        ql_relative_error=native_error, ql_rejection=native_rejection, covariance_min_eigenvalue=float(np.linalg.eigvalsh(covariance)[0]),
        covariance_scale=float(np.max(abs(covariance))), worst_diagonal=worst,
        expected_variance=float(expected_diag[worst]), ingot_variance=float(reconstructed[worst,worst]),
        ql_variance=None if native_variance is None else float(native_variance[worst,worst]))


def _exact_factors():
    monthly = ((1e-14,1e-14,.01,1e-5,.005),(0.,.1,.2,1e-5),(0.,.03,0.,.01,.03),
               (-1,1,1,1,1,1,1,1,1))
    # Also demonstrates native flexible Cholesky itself is not a universal
    # fallback: changing the interval/vol scales changes roundoff behavior.
    annual = ((.15,1e-14,.05,.15,.15),(.01,1e-5,1e-14,1e-14),(0.,)*5,
              (1,1,1,1,1,-1,-1,-1,1))
    return ([_factor_case("monthly_signed_rank_one",*monthly,0.,1/12,noise)
           for noise in (0.,1e-14,1e-10,1e-6,1e-3)]
           + [_factor_case("annual_exact_rank_one",*annual,0.,t,0.) for t in (1.,5.,20.)])


def _optionlet_tails():
    rows = []
    s,k = .001,-.02
    nodes, weights = np.polynomial.legendre.leggauss(96)
    y, w = 32*(nodes+1), 32*weights
    for z in (5.,7.,7.5,8.,8.3,10.,12.,20.,30.,37.):
        for call in (True,False):
            forward = k + (-z if call else z)*s
            exact_z = abs(forward-k)/s
            # Independent positive OTM integral, without subtracting density/CDF.
            integral = np.dot(w, y*np.exp(-y-y*y/(2*exact_z*exact_z)))
            stable = s*exp(-exact_z**2/2)/sqrt(2*pi)/exact_z**2*integral
            expected = ql.bachelierBlackFormula(ql.Option.Call if call else ql.Option.Put,k,forward,s)
            result = float(bachelier_optionlet_unit_value(forward,k,s,call))
            error = abs(result-stable)/stable
            rows.append(dict(z=z, option="call" if call else "put",forward=forward,strike=k,stddev=s,
                expected_stable=stable, expected_ql=expected, actual=result, relative_error=error,
                status="PASS" if result>=0 and error<=1e-7 else "FAIL"))
    return rows


def _sweep():
    rng = np.random.default_rng(17)
    noises = (0.,1e-14,1e-10,1e-6,1e-3)
    intervals = ((0.,1/365),(0.,1/12),(5.,5+1/12),(20.,20+1/12),(0.,1.))
    statistics = {e: dict(cases=0, ingot_failures=0, native_failed_among_ingot_failures=0,
                          accepted_original=0, accepted_native_fallback=0,
                          rejected=0, unexpected_rejections=0, coordinate_changes=0,
                          max_relative_error=0., worst_case=None) for e in noises}
    for trial in range(120):
        rank=int(rng.choice([1,2,3])); basis=rng.standard_normal((9,rank))
        basis/=np.linalg.norm(basis,axis=1,keepdims=True)
        alpha=rng.choice([0.,1e-14,1e-5,.005,.01,.02,.03],size=5)
        sigma=rng.choice([0.,1e-14,1e-5,.05,.1,.2],size=4)
        kappa=rng.choice([0.,.01,.03,.05],size=5)
        for noise in noises:
            corr=(1-noise)*(basis@basis.T)+noise*np.eye(9)
            model=_model(alpha,sigma,kappa,corr)
            stat=statistics[noise]
            for start,end in intervals:
                stat["cases"]+=1
                cov=np.array(cross_asset_transition(model,start,end).covariance)
                initial = _python_ordered_covariance_factor(cov)
                initial_valid = _factor_reconstructs_covariance(initial,cov)
                native = None
                if not initial_valid:
                    try:
                        native = _native_ordered_covariance_factor(cov)
                    except (RuntimeError,ValueError):
                        pass
                    if native is not None and not _factor_reconstructs_covariance(native,cov):
                        native = None
                try:
                    result = _ore_exact_covariance_factor(cov)
                except ValueError as exc:
                    if (noise <= 1e-14 and not initial_valid and native is None
                            and "ORE ordered covariance reconstruction failed" in str(exc)):
                        stat["rejected"]+=1
                    else:
                        stat["unexpected_rejections"]+=1
                    continue
                expected = initial if initial_valid else native
                if expected is None or not np.array_equal(result,expected):
                    stat["coordinate_changes"]+=1
                stat["accepted_original" if initial_valid else "accepted_native_fallback"]+=1
                error=_relative_error(result,cov)
                if error>stat["max_relative_error"]:
                    stat["max_relative_error"]=error
                    stat["worst_case"]=dict(trial=trial,rank=rank,start=start,end=end,
                        alpha=alpha.tolist(),sigma=sigma.tolist(),kappa=kappa.tolist(),basis=basis.tolist())
                if error>COV_TOL:
                    stat["ingot_failures"]+=1
                    try:
                        native_error=_relative_error(_native_factor(cov),cov)
                    except RuntimeError:
                        native_error=float("inf")
                    if native_error>COV_TOL:
                        stat["native_failed_among_ingot_failures"]+=1
    return {str(e):stat for e,stat in statistics.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true",help="also run the deterministic 3,000-case stress sweep")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    receipt=dict(quantlib_version=ql.__version__,numpy_version=np.__version__,covariance_relative_tolerance=COV_TOL,
                 bachelier_tail_relative_tolerance=1e-7, factors=_exact_factors(),optionlet_tails=_optionlet_tails())
    if args.sweep:
        receipt["sweep"]=_sweep()
    output=json.dumps(receipt,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(output)
    print(output,end="")
    failures=any(r["status"]=="FAIL" for k in ("factors","optionlet_tails") for r in receipt[k])
    if args.sweep:
        failures=failures or any(r["ingot_failures"] or r["unexpected_rejections"]
                                 or r["coordinate_changes"] for r in receipt["sweep"].values())
    return int(failures)


if __name__=="__main__":
    raise SystemExit(main())
