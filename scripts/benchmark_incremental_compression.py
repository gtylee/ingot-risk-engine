"""Single amendment of a large source book using exact incremental compression.

Uses the existing independently generated five-currency native benchmark
book and evaluates both updated plans with the ordinary compressed engine.
This is economic float64 net parity, not per-trade ORE float32 report parity.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from benchmark_super_swaps import make_request, rss_gib
from ingot import CompressedAnalyticsRequest, Portfolio, Swap, prepare_compressed_portfolio, run
from ingot.portfolio_compression import prepare_incremental_compression, update_compressed_portfolio


def execute(request, plan, backend):
    return run(CompressedAnalyticsRequest(
        portfolio=plan, market=request.market, model=request.model,
        scenario=request.scenario, credit=request.credit, spots=request.spots,
        backend=backend, model_kind="lgm", workspace_bytes=64*1024**2))


def benchmark(*, count, paths, backend):
    start=perf_counter()
    request=make_request(count,paths)
    source_seconds=perf_counter()-start
    source_args=dict(context=request.context, market_configuration=request.market_configuration,
                     fixings=request.market.fixings, settings=request.settings)
    start=perf_counter()
    initial=prepare_incremental_compression(request.portfolio, **source_args)
    cold_prepare=perf_counter()-start
    trades=request.portfolio.trades
    i=next(i for i in range(len(trades)//2,len(trades)) if isinstance(trades[i], Swap))
    amended=replace(trades[i], legs=tuple(
        replace(leg,fixed_rate=leg.fixed_rate+.0001) if leg.leg_type=="fixed" else leg
        for leg in trades[i].legs))
    updated=Portfolio((*trades[:i],amended,*trades[i+1:]))
    request=replace(request,portfolio=updated)
    start=perf_counter()
    incremental=update_compressed_portfolio(initial,updated)
    update_seconds=perf_counter()-start
    start=perf_counter()
    cold=prepare_compressed_portfolio(updated,**source_args)
    cold_update=perf_counter()-start
    assert incremental.portfolio.identity==cold.identity
    start=perf_counter()
    unchanged=update_compressed_portfolio(incremental,updated)
    noop_seconds=perf_counter()-start
    assert unchanged.portfolio is incremental.portfolio
    start=perf_counter()
    a=execute(request,incremental.portfolio,backend)
    incremental_execution=perf_counter()-start
    start=perf_counter()
    b=execute(request,cold,backend)
    cold_execution=perf_counter()-start
    assert a.paths.identity==b.paths.identity
    np.testing.assert_array_equal(a.raw_net_cube.values.array,b.raw_net_cube.values.array)
    np.testing.assert_array_equal(a.deflated_net_cube.values.array,b.deflated_net_cube.values.array)
    assert a.xva==b.xva
    receipt=incremental.receipt
    assert receipt.same_grid and receipt.compiled_trades==1
    return dict(
        trades=count, currencies=request.model.currencies, paths=paths,
        dates=len(a.paths.grid.calendar_dates), nets=len(a.portfolio.netting_sets),
        contribution_rows=a.portfolio.audit.contribution_count,
        audit_bytes=a.portfolio.audit.retained_bytes,
        contract_buckets=len(a.portfolio.buckets), pricing_buckets=len(a.portfolio.pricing_buckets),
        source_seconds=source_seconds, cold_prepare_seconds=cold_prepare,
        cold_amendment_compile_seconds=cold_update, incremental_compile_seconds=update_seconds,
        noop_seconds=noop_seconds, compile_speedup=cold_update/update_seconds,
        incremental_execution_seconds=incremental_execution, cold_execution_seconds=cold_execution,
        compiled_trades=receipt.compiled_trades, reused_trades=receipt.reused_trades,
        rebuilt_contract_buckets=receipt.rebuilt_contract_buckets,
        reused_contract_buckets=receipt.reused_contract_buckets,
        rebuilt_pricing_shapes=receipt.rebuilt_pricing_shapes,
        reused_pricing_shapes=receipt.reused_pricing_shapes,
        identical_plan_and_net_cube_and_xva=True, plan_identity=a.portfolio.identity,
        raw_net_cube_sha256=sha256(a.raw_net_cube.values.array.tobytes()).hexdigest(),
        scenario_identity=a.paths.identity.run_id, precision=a.precision,
        combined_process_peak_rss_gib=rss_gib())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades",type=int,default=100_000)
    parser.add_argument("--paths",type=int,default=128)
    parser.add_argument("--backend",choices=("numpy","torch-cpu"),default="numpy")
    args=parser.parse_args()
    print(json.dumps(benchmark(count=args.trades,paths=args.paths,backend=args.backend),indent=2))


if __name__=="__main__":
    main()
