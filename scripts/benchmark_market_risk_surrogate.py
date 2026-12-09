"""Development benchmark: actual INGOT pricing on disjoint synthetic P folds.

Run with an environment containing the optional Torch and development extras.
Uses the maintained synthetic test source, not private data or native ORE
output. Exact linear baseline is the optimized typed slab bridge (not a slow
scalar loop). Cap/floor exact baseline is the existing resolved NumPy pricer;
there is no claim this is the fastest possible exact optionlet implementation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

from ingot.market_risk.batched_exact import prepare_batched_exact
from ingot.market_risk.batched_bridge import run_batched_market_risk
from ingot.market_risk.exact_reference import weighted_var_es
from ingot.market_risk.surrogate import fit_gradient_loss_surrogate, refine_surrogate_tail

# Reuse the documented, versioned synthetic development fixture.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "unit" / "market_risk"))
from test_gradient_surrogate import resolved_source, make_batch


def seconds(function):
    start = perf_counter()
    result = function()
    return result, perf_counter() - start


def tail_metrics(risk, exact):
    return {
        "var": risk.var, "es": risk.expected_shortfall,
        "var_abs_error": abs(risk.var-exact.var),
        "es_abs_error": abs(risk.expected_shortfall-exact.expected_shortfall),
        "var_relative_error": abs(risk.var-exact.var)/max(abs(exact.var),1e-30),
        "es_relative_error": abs(risk.expected_shortfall-exact.expected_shortfall)/max(abs(exact.expected_shortfall),1e-30),
    }


def run_book(include_options, sizes, ranks):
    (book, source), source_seconds = seconds(lambda: resolved_source(include_options))
    linear, linear_compile = ((None, 0.) if include_options else
                              seconds(lambda: prepare_batched_exact(**source)))
    training = make_batch(book, "train", 512, 7238)
    calibration = make_batch(book, "calibration", 256, 7239)
    levels = (.99, .999)
    data = {"trade_ids": book.trade_ids, "axis": book.risk_axis.identity,
            "factors": len(book.risk_axis.keys), "exact_anchor": book.base_npv,
            "source_seconds": source_seconds, "linear_compile_seconds": linear_compile,
            "train_rows": 512, "calibration_rows": 256,
            "training_digest": training.digest, "calibration_digest": calibration.digest,
            "fits": {}, "heldback": {}}
    fits = {}
    for rank in ranks:
        fitted, elapsed = seconds(lambda: fit_gradient_loss_surrogate(
            book, training, calibration, rank=rank, residual_coverage=.99))
        fits[rank] = fitted
        data["fits"][rank] = {"seconds": elapsed, "radius": fitted.residual_radius,
                              "exact_training": 512 if rank else 0, "exact_calibration": 256,
                              "fit_identity": fitted.identity}
    for n in sizes:
        # Seed differs from fitting/calibration and other holdbacks; one
        # deliberately out-of-support stress is reported separately.
        batch = make_batch(book, f"holdout-{n}", n, 9500+n, stress=True)
        exact, elapsed = seconds(lambda: book.exact_risk(batch, levels)
            if include_options else run_batched_market_risk(linear, batch, levels))
        actual = exact.losses
        entry = {"exact_seconds": elapsed, "digest": batch.digest,
                 "exact_base": exact.base.npv,
                 "exact": {str(t.confidence): {"var": t.var, "es": t.expected_shortfall}
                           for t in exact.tail_risk}, "candidates": {}}
        for rank, model in fits.items():
            pred, prediction_seconds = seconds(lambda: model.predict(batch))
            proxy = pred.losses.array
            errors = np.abs(actual-proxy)
            # All candidates see the identical frozen holdback. No parameter,
            # rank or coverage is selected against these resulting errors.
            record = {"predict_seconds": prediction_seconds, "mae": float(np.mean(errors)),
                      "rmse": float(np.sqrt(np.mean(errors**2))), "max_error": float(np.max(errors)),
                      "marginal_coverage_nonstress": float(np.mean(errors[:-1] <= pred.residual_radius)),
                      "stress_loss": float(actual[-1]), "stress_proxy": float(proxy[-1]),
                      "out_of_support": len(pred.out_of_support_ids), "tail": {}}
            for reference in exact.tail_risk:
                p, tail_seconds = seconds(lambda: weighted_var_es(proxy, batch.weights,
                                                                reference.confidence))
                # Explicit total budget rule; out-of-support rows cost exact
                # prices first. Another 5% of the book may be ranked.
                budget = min(n, len(pred.out_of_support_ids) + int(.05*n))
                refined, refine_seconds = seconds(lambda: refine_surrogate_tail(
                    model, batch, confidence=reference.confidence,
                    max_reprices=budget, batch_size=128))
                exact_ids = set(dict(refined.refinement.exact_losses))
                true_tail = {name for name, loss in zip(batch.scenario_ids, actual, strict=True)
                             if loss >= reference.var}
                record["tail"][str(reference.confidence)] = {
                    "proxy": tail_metrics(p, reference),
                    "proxy_reducer_seconds": tail_seconds,
                    "refined": tail_metrics(refined.risk, reference),
                    "refine_seconds_including_prediction": refine_seconds,
                    "exact_count": refined.exact_count,
                    "exact_tail_recall": len(exact_ids & true_tail)/len(true_tail),
                    "certification": refined.refinement.certification,
                    "contradictions": len(refined.refinement.contradicted_ids),
                }
            entry["candidates"][rank] = record
            print(f"{'options' if include_options else 'linear'} n={n} rank={rank}: "
                  f"exact {elapsed:.3f}s, predict {prediction_seconds:.3f}s, "
                  f"RMSE {record['rmse']:.2f}, mandatory exact {record['out_of_support']}",
                  flush=True, file=sys.stderr)
        data["heldback"][n] = entry
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2000,10000])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch_import_seconds = perf_counter()-start
    out = {"scope": "synthetic deterministic P-measure risk; nonstress iid; one added stress; no hard bounds",
           "numpy": np.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
           "torch_initialization_seconds": torch_import_seconds,
           "linear": run_book(False, args.sizes, (0, 6)),
           "mixed_capfloor": run_book(True, args.sizes, (0, 6, 11))}
    rendered = json.dumps(out, indent=2)
    if args.output:
        args.output.write_text(rendered+"\n")
    print(rendered)


if __name__ == "__main__":
    main()
