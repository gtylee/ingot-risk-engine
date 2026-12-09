"""Synthetic correlated four-option PFE and idealized frozen-VM closeout pilot.

All sampled marks use the shared INGOT Black payoff kernel. An independent
QuantLib BlackCalculator prices every row in the nominal pool; a separate
larger draw estimates the population quantile. No proprietary market data,
model recalibration, actual CSA lifecycle, or ORE report parity is claimed.
"""
from __future__ import annotations

import argparse
from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil, exp, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import QuantLib as ql

from ingot.exposure.proxy_stratification import (
    ExposurePoint, delta_proxy_scores, prepare_proxy_stratification,
)
from ingot.exposure.proxy_stratified import (
    ExactPfeSample, ProxyStratifiedPfeRequest, estimate_proxy_stratified_pfe,
)
from ingot.numerical.backend import NumericalBackend
from ingot.products.black_option import black_graph_value
from ingot.scenario_identity import ScenarioIdentity


R = .02
VOL = .25
ASOF = date(2025, 1, 2)
OBSERVATION = date(2025, 7, 2)
CLOSEOUT = date(2025, 7, 16)
MATURITY = date(2027, 1, 2)
EXPOSURE_TIME = (OBSERVATION-ASOF).days/365
REMAINING = (MATURITY-OBSERVATION).days/365
GAP = (CLOSEOUT-OBSERVATION).days/365
CORRELATION = .35
CONFIDENCE = .99
CUTS = (.90, .95, .98, .99)
# Signed positions: long nearer and short farther strike on each asset.
TERMS = ((0, 100., True, 1.1), (0, 120., True, -.65),
         (1, 95., False, .8), (1, 80., False, -.35))
BACKEND = NumericalBackend.numpy()


def timed(fn):
    start = perf_counter()
    result = fn()
    return result, perf_counter()-start


def digest(data):
    return sha256(np.asarray(data, dtype="<f8").tobytes()).hexdigest()


def states(size, seed):
    z = np.random.default_rng(seed).standard_normal((size, 4))
    root = np.array([[1., CORRELATION], [0., sqrt(1-CORRELATION**2)]])
    shocks, gap_shocks = z[:, :2] @ root, z[:, 2:] @ root
    drift = R-.5*VOL**2
    at_default = 100.*np.exp(drift*EXPOSURE_TIME + VOL*sqrt(EXPOSURE_TIME)*shocks)
    at_closeout = at_default*np.exp(drift*GAP + VOL*sqrt(GAP)*gap_shocks)
    return at_default, at_closeout


def mark(spots, remaining):
    """Actual INGOT exact float64 Black kernel for four signed positions."""
    discount = exp(-R*remaining)
    stddev = BACKEND.array(VOL*sqrt(remaining))
    net = np.full(len(spots), -8., dtype=float)
    for asset, strike, call, amount in TERMS:
        forward = BACKEND.array(spots[:, asset]/discount)
        value = black_graph_value(
            forward, BACKEND.array(strike), stddev, call, ops=BACKEND,
        )
        net += amount*discount*value
    return net


def mark_ql(spots, remaining):
    """Independent scalar direct QL valuation, not the INGOT payoff formula."""
    discount = exp(-R*remaining)
    stddev = VOL*sqrt(remaining)
    net = np.full(len(spots), -8., dtype=float)
    for asset, strike, call, amount in TERMS:
        payoff = ql.PlainVanillaPayoff(ql.Option.Call if call else ql.Option.Put, strike)
        forward = spots[:, asset]/discount
        values = np.fromiter(
            (ql.BlackCalculator(payoff, float(f), stddev, discount).value() for f in forward),
            dtype=float, count=len(forward),
        )
        net += amount*values
    return net


def deltas(spots, remaining):
    """Exact vectorized analytical Black deltas for the cheap ranking proxy."""
    result = np.zeros_like(spots)
    stddev = VOL*sqrt(remaining)
    for asset, strike, call, amount in TERMS:
        d1 = (np.log(spots[:, asset]/strike) + R*remaining)/stddev + .5*stddev
        cdf = .5*BACKEND.erfc(-d1/sqrt(2.))
        result[:, asset] += amount*(cdf if call else cdf-1.)
    return result


def deltas_ql(spots, remaining):
    discount = exp(-R*remaining)
    result = np.zeros_like(spots)
    for asset, strike, call, amount in TERMS:
        payoff = ql.PlainVanillaPayoff(ql.Option.Call if call else ql.Option.Put, strike)
        for i, spot in enumerate(spots[:,asset]):
            result[i,asset] += amount*ql.BlackCalculator(
                payoff, float(spot/discount), VOL*sqrt(remaining), discount,
            ).delta(float(spot))
    return result


def signed_marks(trajectory, closeout, mark_function=mark):
    st, su = trajectory
    before = mark_function(st, REMAINING)
    if not closeout:
        return before
    # Simplified fully settled frozen VM = V(t), with no gap flows/interest.
    return mark_function(su, REMAINING-GAP)-before


def proxy_scores(trajectory, closeout, dynamic=False):
    st, su = trajectory
    anchor = np.array([[100., 100.]])
    if closeout:
        return delta_proxy_scores(
            factor_moves=su-st,
            deltas=deltas(st, REMAINING) if dynamic else deltas(anchor, REMAINING)[0],
            positive_part=True,
        )
    return delta_proxy_scores(
        factor_moves=st-anchor,
        deltas=deltas(anchor, REMAINING)[0],
        reference_mark=float(mark(anchor, REMAINING)[0]),
        positive_part=True,
    )


def reference_quantile(signed):
    x = np.sort(np.maximum(signed, 0.))
    return float(x[ceil(Fraction(str(CONFIDENCE))*len(x))-1])


def point_for(size, closeout, trajectory_digest):
    return ExposurePoint(
        identity=ScenarioIdentity(
            f"independent-seeded-GBM:{trajectory_digest}", "USD", "USD", "risk_neutral",
            ASOF, "ACT/365F", tuple(range(size)),
        ),
        netting_set="synthetic-offsetting-option-net",
        observation_date=OBSERVATION,
        closeout_date=CLOSEOUT if closeout else None,
        exposure_definition=("idealized-full-frozen-VM-no-gap-interest-or-payments"
                             if closeout else "signed-net-options-plus-fixed-liability"),
    )


def make_plan(point, trajectory, closeout, method):
    if method == "simple_mc":
        plan, prepare_seconds = timed(lambda:prepare_proxy_stratification(
            point=point, proxy_id="no-proxy-one-stratum", stratum_labels=["all"]*len(trajectory[0]),
        ))
        return plan, 0., prepare_seconds
    scores, proxy_seconds = timed(lambda:proxy_scores(
        trajectory, closeout, dynamic=method=="dynamic_delta",
    ))
    plan, prepare_seconds = timed(lambda:prepare_proxy_stratification(
        point=point, proxy_id=method, proxy_scores=scores, stratum_cuts=CUTS,
    ))
    return plan, proxy_seconds, prepare_seconds


def sample_metrics(plan, trajectory, closeout, full_oracle, pool_reference,
                   independent_reference, budget, repeats, proxy_seconds, prepare_seconds):
    estimates = []
    elapsed = []
    prices_elapsed = []
    cdf_at_reference = []
    cdf_se = []
    max_error = 0.
    for rep in range(repeats):
        exact_calls = []

        def evaluate_exact(point, ids):
            ix = np.asarray(ids, dtype=np.intp)
            actual, cost = timed(lambda:signed_marks(tuple(x[ix] for x in trajectory), closeout))
            prices_elapsed.append(cost)
            exact_calls.append(len(ids))
            return ExactPfeSample(point, ids, actual)

        receipt, cost = timed(lambda:estimate_proxy_stratified_pfe(
            ProxyStratifiedPfeRequest(plan, budget, 9000+rep, CONFIDENCE),
            evaluate_exact=evaluate_exact,
        ))
        assert exact_calls == [budget] and len(set(receipt.selected_ids)) == budget
        oracle = full_oracle[np.asarray(receipt.selected_ids, dtype=np.intp)]
        max_error = max(max_error, float(np.max(np.abs(oracle-receipt.exact_sample.signed_marks.array))))
        estimates.append(receipt.pfe)
        elapsed.append(cost)
        if rep == 0:
            audit = dict(
                selected_ids=receipt.selected_ids,
                receipt_digest=receipt.digest,
                population_counts=[x.population_count for x in receipt.selections],
                sample_counts=[x.sample_count for x in receipt.selections],
            )
        cdf = receipt.cdf_at(pool_reference)
        cdf_at_reference.append(cdf.estimate)
        if cdf.standard_error is not None:
            cdf_se.append(cdf.standard_error)

    values = np.asarray(estimates)
    times = np.asarray(elapsed)
    errors = (values-pool_reference)/pool_reference
    independent_errors = (values-independent_reference)/independent_reference
    mean_seconds = float(np.mean(times))
    return {
        "method": plan.proxy_id,
        "budget": budget,
        "repeats": repeats,
        "plan_digest": plan.digest,
        "audit_first_draw": audit,
        "exact_mark_max_abs_error_vs_ql": max_error,
        "pool_rmse_pct": 100*float(np.sqrt(np.mean(errors**2))),
        "pool_bias_pct": 100*float(np.mean(errors)),
        "independent_reference_rmse_pct": 100*float(np.sqrt(np.mean(independent_errors**2))),
        "independent_reference_bias_pct": 100*float(np.mean(independent_errors)),
        "mean_estimate": float(np.mean(values)),
        "cdf_at_fixed_true_pool_quantile_mean": float(np.mean(cdf_at_reference)),
        "cdf_at_fixed_true_pool_quantile_empirical_sd": float(np.std(cdf_at_reference)),
        "cdf_at_fixed_true_pool_pfe_mean_estimated_variance": (
            float(np.mean(np.asarray(cdf_se)**2)) if len(cdf_se)==repeats else None
        ),
        "proxy_score_seconds": proxy_seconds,
        "strata_preparation_seconds": prepare_seconds,
        "warm_mean_end_to_end_seconds": mean_seconds,
        "warm_median_end_to_end_seconds": float(np.median(times)),
        "mean_exact_mark_seconds": float(np.mean(prices_elapsed)),
        "cold_mean_seconds_including_proxy_and_plan": proxy_seconds+prepare_seconds+mean_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=50000)
    parser.add_argument("--reference", type=int, default=200000)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--budgets", type=int, nargs="+", default=[100,250,500])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.pool, args.reference, args.repeats, *args.budgets) <= 0 or max(args.budgets) > args.pool:
        parser.error("population, reference and sample counts must be positive and budget <= pool")

    pool, pool_simulation_seconds = timed(lambda:states(args.pool, 5501))
    independent, independent_simulation_seconds = timed(lambda:states(args.reference, 79011))
    pool_digest = digest(np.column_stack(pool))
    delta_error = float(np.max(np.abs(deltas(pool[0][:128], REMAINING)
                                          - deltas_ql(pool[0][:128], REMAINING))))
    assert delta_error < 1e-12

    report = dict(
        scope="synthetic correlated four-option book; conditional fixed-pool design experiment, no certified quantile or actual CSA",
        numpy=np.__version__, quantlib=ql.__version__,
        pool=args.pool, independent_size=args.reference,
        pool_seed=5501, independent_seed=79011,
        sampling_seed_first=9000, sampling_seed_last=9000+args.repeats-1,
        source_pool_digest=pool_digest,
        independent_source_digest=digest(np.column_stack(independent)),
        q=CONFIDENCE, stratum_cuts=CUTS, option_terms=TERMS, rate=R, volatility=VOL,
        correlation=CORRELATION, asof=ASOF.isoformat(), observation=OBSERVATION.isoformat(),
        closeout_date=CLOSEOUT.isoformat(), maturity=MATURITY.isoformat(), day_count="ACT/365F",
        exposure_time=EXPOSURE_TIME, gap_years=GAP,
        remaining_years=REMAINING, fixed_liability=-8.,
        pool_simulation_seconds=pool_simulation_seconds,
        independent_simulation_seconds=independent_simulation_seconds,
        dynamic_delta_max_abs_error_vs_ql_128_paths=delta_error,
        cases={},
    )
    for closeout in (False, True):
        label = "frozen_vm_closeout" if closeout else "ordinary_net_exposure"
        actual, full_kernel_seconds = timed(lambda:signed_marks(pool, closeout))
        actual_ql, full_ql_seconds = timed(lambda:signed_marks(pool, closeout, mark_ql))
        reference_error = float(np.max(np.abs(actual-actual_ql)))
        assert reference_error < 1e-10, reference_error
        reference, independent_kernel_seconds = timed(lambda:signed_marks(independent, closeout))
        pool_pfe = reference_quantile(actual_ql)
        kernel_pfe, full_reduction_seconds = timed(lambda:reference_quantile(actual))
        assert abs(kernel_pfe-pool_pfe) < 1e-10
        independent_pfe = reference_quantile(reference)
        case = dict(
            exact_pool_pfe=pool_pfe,
            independent_large_draw_pfe=independent_pfe,
            full_pool_exact_kernel_seconds=full_kernel_seconds,
            full_pool_empirical_reduction_seconds=full_reduction_seconds,
            full_pool_exact_kernel_plus_reduction_seconds=full_kernel_seconds+full_reduction_seconds,
            full_pool_ql_seconds=full_ql_seconds,
            full_pool_kernel_vs_ql_max_abs_error=reference_error,
            independent_kernel_seconds=independent_kernel_seconds,
            exact_pool_marks_sha256=digest(actual_ql),
            results=[],
        )
        report["cases"][label] = case
        point = point_for(args.pool, closeout, pool_digest)
        methods = ("simple_mc", "frozen_delta", "dynamic_delta") if closeout else ("simple_mc", "frozen_delta")
        for method in methods:
            plan, proxy_seconds, prepare_seconds = make_plan(point, pool, closeout, method)
            for budget in args.budgets:
                result = sample_metrics(
                    plan, pool, closeout, actual_ql, pool_pfe, independent_pfe,
                    budget, args.repeats, proxy_seconds, prepare_seconds,
                )
                result["method_label"] = method
                case["results"].append(result)
                print(label, method, budget, "RMSE %", round(result["pool_rmse_pct"], 3),
                      "warm seconds", round(result["warm_mean_end_to_end_seconds"], 5),
                      "cold seconds", round(result["cold_mean_seconds_including_proxy_and_plan"],5),
                      flush=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n")
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
