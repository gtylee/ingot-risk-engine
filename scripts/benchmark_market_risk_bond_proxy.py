"""Bounded derivative-free tree/lattice ranking experiment (no bond AAD).

Two independent exact INGOT native product calls, separate EUR and GBP books.
The source uses fixed short-rate model parameters and fixed lattice resolution,
not a volatility or model calibration. Synthetic market shifts, disjoint
train/calibration/holdout. The quadratic is a fitted approximation, and
empirical residual intervals do not certify a rank or tail risk.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.rank_refinement import refine_tail_risk
from ingot.products.callable_bond import HullWhiteCallableModel, price_callable_bond
from ingot.products.convertible_bond import price_convertible_bond

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "unit" / "products"))
from test_callable_bond import callable_contract, BondExercise, EVENT, market as callable_market
from test_convertible_bond import _case as convertible_case, _curve


def callable_evaluator():
    contract = callable_contract(BondExercise(EVENT, "Call", 100))
    model = HullWhiteCallableModel(.03, .01, 96)
    def price(z):
        return price_callable_bond(contract, callable_market(rate=.021+.005*z[0]), model).signed_npv
    return price, ("parallel_reference_and_income_rate_50bp",), (7.,)


def convertible_evaluator():
    contract, market = convertible_case(face=100_000., holdings=10.)
    def price(z):
        rate = .03 + .005*z[0]
        curve = _curve(market.asof, contract.bond.currency, market.discount_curve.curve_id,
                       rate, clock=market.discount_curve.day_count)
        moved = replace(
            market, discount_curve=curve, equity_risk_free_curve=curve,
            spot=replace(market.spot, value=market.spot.value*(1+.08*z[1])),
            volatility=replace(market.volatility, volatility=market.volatility.volatility*(1+.15*z[2])),
            issuer_spread=replace(market.issuer_spread, spread=market.issuer_spread.spread*(1+.2*z[3])),
        )
        return price_convertible_bond(contract, moved, time_steps=128).signed_npv
    return price, ("shared_flat_rate_50bp", "spot_8pct_relative", "flat_vol_15pct_relative",
                   "issuer_spread_20pct_relative"), (6., -4.5, 3.5, 4.)


def features(rows):
    d = rows.shape[1]
    return np.column_stack([rows, *[rows[:, i]*rows[:, j] for i in range(d) for j in range(i, d)]])


def elapsed(function):
    t = perf_counter()
    result = function()
    return result, perf_counter()-t


def experiment(name, factory, n):
    price, coordinates, stress = factory()
    d = len(coordinates)
    train = np.clip(np.random.default_rng(15).normal(size=(128,d)), -3.8, 3.8)
    cal = np.clip(np.random.default_rng(16).normal(size=(128,d)), -3.8, 3.8)
    holdout = np.clip(np.random.default_rng(17).normal(size=(n,d)), -3.8, 3.8)
    holdout[-1] = stress

    def fit():
        anchor = float(price(np.zeros(d)))
        actual_train = np.asarray([anchor-price(row) for row in train])
        coefs, _, rank, _ = np.linalg.lstsq(features(train), actual_train, rcond=None)
        if rank != len(coefs):
            raise ValueError("rank-deficient derivative-free training source")
        cal_losses = np.asarray([anchor-price(row) for row in cal])
        residuals = np.abs(cal_losses-features(cal)@coefs)
        radius = float(np.sort(residuals)[127])  # ceil(129*.99)=128.
        return anchor, coefs, radius

    (anchor, coefficients, radius), fit_seconds = elapsed(fit)
    exact, exact_seconds = elapsed(lambda: np.asarray([anchor-price(row) for row in holdout]))
    ids = tuple(f"holdout-{i}" for i in range(n))
    source_rows = dict(zip(ids, holdout, strict=True))
    outside = (np.any(np.abs(holdout) > np.max(np.abs(train),axis=0),axis=1)
               | (np.linalg.norm(holdout,axis=1) > np.max(np.linalg.norm(train,axis=1))))
    mandatory = tuple(ids[i] for i in np.flatnonzero(outside))
    pred, predict_seconds = elapsed(lambda: features(holdout)@coefficients)
    result = {"case": name, "scope": "actual finite-resolution native INGOT lattice; no AAD",
              "coordinates": coordinates, "stress": stress, "exact_anchor": anchor,
              "training_rows":len(train), "calibration_rows":len(cal), "holdout_rows":n,
              "fit_seconds": fit_seconds, "predict_seconds":predict_seconds,
              "exact_seconds":exact_seconds,"radius":radius,
              "mae":float(np.mean(np.abs(exact-pred))),
              "nonstress_coverage":float(np.mean(np.abs(exact[:-1]-pred[:-1]) <= radius)),
              "stress_loss":float(exact[-1]),"stress_proxy":float(pred[-1]),
              "mandatory_exact":len(mandatory),"tail":{}}

    for confidence in (.99, .999):
        oracle = weighted_var_es(exact,np.ones(n),confidence)
        proxy = weighted_var_es(pred,np.ones(n),confidence)
        def refine():
            # Reprice independently, never look up the heldback oracle values
            # for scenario selection or an exact callback.
            seed = {name: anchor-price(source_rows[name]) for name in mandatory}
            return refine_tail_risk(
                ids,pred-radius,pred+radius,
                lambda names: [anchor-price(source_rows[name]) for name in names],
                confidence=confidence,weights=np.ones(n),assurance="statistical",
                exact_losses=seed,max_reprices=min(n-len(mandatory),int(.05*n)),batch_size=128)
        refined, refine_seconds=elapsed(refine)
        merged=pred.copy()
        for item, value in refined.exact_losses:
            merged[int(item.rsplit("-",1)[1])]=value
        risk=weighted_var_es(merged,np.ones(n),confidence)
        oracle_ids={i for i,v in zip(ids,exact,strict=True) if v>=oracle.var}
        exact_ids=set(dict(refined.exact_losses))
        result["tail"][str(confidence)] = {
            "oracle":[oracle.var,oracle.expected_shortfall],
            "proxy":[proxy.var,proxy.expected_shortfall],
            "refined":[risk.var,risk.expected_shortfall],
            "exact_count":len(exact_ids), "exact_tail_recall":len(exact_ids&oracle_ids)/len(oracle_ids),
            "certification":refined.certification,"contradictions":len(refined.contradicted_ids),
            "refine_seconds":refine_seconds}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,default=2000)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    out={name:experiment(name,factory,args.rows) for name,factory in
         (("callable_eur_96_steps",callable_evaluator),("convertible_gbp_128_steps",convertible_evaluator))}
    result=json.dumps(out,indent=2)
    if args.output:
        args.output.write_text(result+"\n")
    print(result)


if __name__=="__main__":
    main()
