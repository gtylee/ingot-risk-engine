"""Development benchmark: matched native and opt-in sparse CPU forwards.

Use repository root and src on PYTHONPATH. The native LGM test fixture defines
the synthetic market; no ORE application or stored oracle is needed at runtime.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import resource
import sys
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from math import exp
from pathlib import Path
from statistics import median
from time import perf_counter

START = perf_counter()
import numpy as np

from ingot import Portfolio
from ingot.aad_lgm import prepare_lgm_xva, evaluate_lgm_xva
from ingot.exposure.kernels import cva_dva_endpoint_values
from ingot.native_scenarios import _compile, _market, _bindings, _netting, native_credit_inputs
from ingot.numerical.backend import NumericalBackend
from ingot.scenario_pricing.lgm_swap_paths import price_lgm_swap_path_marks
from tests.unit.numerical.test_lgm_xva_aad import request, ASOF, HORIZON

OUTPUTS = ("raw_marks", "numeraires", "deflated_marks", "raw_epe", "raw_ene",
           "deflated_epe", "deflated_ene", "npv", "cva", "dva")


def make_request(trade_count, paths, nodes, varied):
    req = request("GBP", pair=True)
    template = req.portfolio.trades
    trades = []
    for i in range(trade_count):
        old = template[i % 2]
        maturity = date(2026 + i % 2, 4, 2)
        start = old.legs[0].start
        if varied:
            start += timedelta(days=i)
            maturity += timedelta(days=i)
        legs = tuple(replace(leg, start=start, end=maturity,
                             notional=leg.notional * (.8 + .035 * (i % 11)),
                             fixed_rate=(leg.fixed_rate + .00025 * (i % 7))
                             if leg.leg_type == "fixed" else None) for leg in old.legs)
        trades.append(replace(old, trade_id=f"bench-{i:04}", legs=legs))
    curves = []
    for j, curve in enumerate(req.market.curves):
        k = nodes // 2 + (nodes % 2 if j == 1 else 0)
        dates = [ASOF + timedelta(days=round(i * (HORIZON - ASOF).days / k))
                 for i in range(1, k + 1)]
        dfs = [exp(-(.034 + .005 * j + .001 * i / k) *
                   ((day-ASOF).days / (360 if curve.day_count == "A360" else 365)))
               for i, day in enumerate(dates, 1)]
        curves.append(replace(curve, knots=((ASOF, 1.), *zip(dates, dfs))))
    observations = tuple(sorted({ASOF, date(2027, 5, 1), *(
        date(2024 + (m - 1) // 12, (m - 1) % 12 + 1, 1) for m in range(4, 41, 3))}))
    assert observations[-1] >= max(leg.end for t in trades for leg in t.legs)
    return replace(req, portfolio=Portfolio(tuple(trades)),
                   market=replace(req.market, curves=tuple(curves)),
                   scenario=replace(req.scenario, path_count=paths, observation_dates=observations))


def native_prepare(req):
    flows = _compile(req)
    market = _market(req, flows, {c.curve_id: c.resolve(req.context.asof) for c in req.market.curves})
    binds = _bindings(req, flows, market)
    assignments = _netting(req)
    credits = native_credit_inputs(req, market.paths.grid.calendar_dates,
                                   market.paths.grid.model_clock,
                                   tuple(dict.fromkeys(assignments.netting_sets)))
    return market, binds, assignments, credits


def native_forward(setup):
    """Actual optimized native marks, matched no-PFE exposure workload."""
    market, binds, assignments, credits = setup
    start = perf_counter()
    marks = price_lgm_swap_path_marks(binds)
    raw = np.stack([marks.marks[t].T for t in assignments.trade_ids])
    mark_time = perf_counter() - start
    numeraires = market.paths.numeraires[market.measure_currency].T
    deflated = raw / numeraires[None, :, :]
    nets = tuple(dict.fromkeys(assignments.netting_sets))
    pe, ne, dpe, dne, cva, dva = [], [], [], [], [], []

    def profile(v):
        return np.maximum(v, 0).sum(0) / v.shape[0], np.maximum(-v, 0).sum(0) / v.shape[0]

    for net in nets:
        inds = [i for i, x in enumerate(assignments.netting_sets) if x == net]
        rn, dn = raw[inds[0]], deflated[inds[0]]
        for i in inds[1:]:
            rn = rn + raw[i]
            dn = dn + deflated[i]
        pos, neg = profile(rn)
        dp, neg_df = profile(dn)
        pe.append(pos)
        ne.append(neg)
        dpe.append(dp)
        dne.append(neg_df)
        c, d = cva_dva_endpoint_values(dp, neg_df, credits[net])
        cva.append(c)
        dva.append(d)
    return dict(raw_marks=raw, numeraires=numeraires, deflated_marks=deflated,
                raw_epe=np.array(pe), raw_ene=np.array(ne), deflated_epe=np.array(dpe),
                deflated_ene=np.array(dne), npv=np.array(raw[:, :, 0].sum() / raw.shape[1]),
                cva=np.array(cva), dva=np.array(dva)), mark_time


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("native", "graph-np", "graph-torch", "sparse-np", "sparse-torch"))
    parser.add_argument("--trades", type=int, default=2)
    parser.add_argument("--paths", type=int, default=64)
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--varied", action="store_true")
    parser.add_argument("--date-block", type=int, default=4)
    parser.add_argument("--workspace", type=int, default=64, help="pricing scratch estimate MiB")
    parser.add_argument("--path-batch", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--save-npz", action="store_true", help="save full outputs (can be hundreds of MiB)")
    args = parser.parse_args()
    if args.mode.endswith("torch"):
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        backend = NumericalBackend.torch()
    elif args.mode != "native":
        backend = NumericalBackend.numpy()
    import_seconds = perf_counter() - START
    import_rss = rss_mib()
    req = make_request(args.trades, args.paths, args.nodes, args.varied)
    t = perf_counter()
    if args.mode == "native":
        plan = native_prepare(req)
        identity = plan[0].paths.identity
        state = plan[0].paths.rate_states[req.context.base_currency]
    elif args.mode.startswith("graph-"):
        plan = prepare_lgm_xva(req)
        identity, state = plan.scenario_identity, plan.state.array
    else:
        from ingot.aad_lgm_sparse import PreparedSparseLgmForward, SparseLgmForwardCpu
        plan = PreparedSparseLgmForward(req, date_block_size=args.date_block)
        bound = SparseLgmForwardCpu(plan, backend=backend, workspace_bytes=args.workspace * 1024**2,
                                   path_batch_size=args.path_batch)
        identity, state = plan.scenario_identity, plan.state.array
    setup = perf_counter() - t
    setup_rss = rss_mib()
    times, marks = [], []
    for i in range(args.repeat):
        gc.collect()
        t = perf_counter()
        if args.mode == "native":
            result, mark = native_forward(plan)
            marks.append(mark)
        else:
            if args.mode.startswith("graph-"):
                with torch.no_grad() if args.mode.endswith("torch") else contextlib.nullcontext():
                    graph = evaluate_lgm_xva(plan, backend=backend)
            else:
                graph = bound.evaluate()
            result = {name: np.asarray(getattr(graph, name)) for name in OUTPUTS}
            assert graph.crn_source_identity == identity
            del graph
        times.append(perf_counter() - t)
        if i < args.repeat - 1:
            del result
    peak = rss_mib()  # before potentially enormous comparison/write copies
    diffs = {}
    if args.compare:
        with np.load(args.compare) as expected:
            for name, array in result.items():
                diffs[name] = float(np.max(np.abs(array - expected[name])))
                np.testing.assert_allclose(array, expected[name], atol=1e-7, rtol=1e-12)
    receipt = dict(mode=args.mode, trades=args.trades, paths=args.paths, nodes=args.nodes,
                   dates=result["numeraires"].shape[1], varied=args.varied, threads=args.threads,
                   date_block=args.date_block, workspace=args.workspace, path_batch=args.path_batch,
                   import_seconds=import_seconds, setup_seconds=setup, forward_seconds=times,
                   warm_median=median(times[1:] or times), mark_seconds=marks, rss_mib=peak,
                   import_peak_mib=import_rss, setup_peak_mib=setup_rss,
                   increment_rss_mib=peak-import_rss,
                   output_bytes=sum(x.nbytes for x in result.values()), state_bytes=state.nbytes,
                   state_sha256=sha256(state.tobytes()).hexdigest(), scenario_identity=repr(identity),
                   diff=diffs, objectives={n: result[n].tolist() for n in ("npv", "cva", "dva")},
                   numpy=np.__version__, torch=torch.__version__ if args.mode.endswith("torch") else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2))
    if args.save_npz:
        np.savez(args.out.with_suffix(".npz"), **result)
    # Keep huge path ID tuple in the receipt, not stdout.
    print(json.dumps({k: v for k, v in receipt.items() if k != "scenario_identity"}), flush=True)


if __name__ == "__main__":
    main()
