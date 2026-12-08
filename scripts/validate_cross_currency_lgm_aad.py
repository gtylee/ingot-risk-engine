"""Native fixed-CRN multicurrency local swaps/FX forward proof and staged AAD."""
from __future__ import annotations

import argparse
import json
import resource
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ingot import Portfolio
from ingot.aad_lgm_cross_currency import (
    PreparedCrossCurrencyLgm, SparseLgmForwardCpu, evaluate_cross_currency_path_slice,
    differentiate_sparse_lgm_xva, run_cross_currency_lgm,
)
from ingot.domain.trades import Swap
from ingot.numerical.backend import NumericalBackend
from tests.unit.numerical.test_lgm_cross_currency_aad import (
    cross_request, bumped_cross_request, _native_values, _signs,
)
from tests.unit.numerical.test_lgm_multicurrency_aad import multi_request


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)


def make_book(reporting,paths,groups,currencies=2,grid_dates=0):
    order=("USD","GBP","EUR","CHF","JPY")
    if currencies==2:
        if reporting not in ("GBP","USD") or grid_dates:
            raise ValueError("two-currency benchmark is the GBP/USD baseline without extra observations")
        req=cross_request(reporting,paths=paths)
    else:
        codes=(reporting,*(ccy for ccy in order if ccy!=reporting))[:currencies]
        req=multi_request(codes,paths=paths,grid_dates=grid_dates)
    trades=[]
    for j in range(groups):
        for trade in req.portfolio.trades:
            changes=dict(trade_id=f"{trade.trade_id}-{j}")
            if isinstance(trade,Swap):
                changes["legs"]=tuple(replace(l,notional=l.notional*(1+.03*j),
                    fixed_rate=l.fixed_rate+.0001*j if l.fixed_rate is not None else None)
                    for l in trade.legs)
            else:
                changes.update(bought_amount=trade.bought_amount*(1+.02*j),
                               sold_amount=trade.sold_amount*(1+.02*j))
            trades.append(replace(trade,**changes))
    return replace(req,portfolio=Portfolio(tuple(trades)))


def compare_forward(plan,bound,paths,ex,xva,values,maxima):
    graph=bound.evaluate(factor_values=values)
    def cmp(name,a,b,tol=1e-7):
        error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        maxima[name]=max(maxima.get(name,0.),error)
        np.testing.assert_allclose(a,b,atol=tol,rtol=1e-12)
    cmp("raw_marks",graph.raw_marks,ex.raw_cube.marks.array)
    cmp("deflated_marks",graph.deflated_marks,ex.deflated_cube.values.array)
    cmp("NPV_CVA_DVA",(graph.npv,graph.cva.sum(),graph.dva.sum()),_native_values(ex,xva))
    for i,net in enumerate(graph.netting_sets):
        for name,expected in (("raw_epe",ex.profiles[net].epe),("raw_ene",ex.profiles[net].ene),
                              ("deflated_epe",ex.deflated_profiles[net].epe),
                              ("deflated_ene",ex.deflated_profiles[net].ene)):
            cmp(name,getattr(graph,name)[i],expected)
    for factor in plan.request.model.fx_factors:
        pair=factor.pair
        for d0 in range(0,len(plan.dates),plan.date_block_size):
            d1=min(d0+plan.date_block_size,len(plan.dates))
            diag=evaluate_cross_currency_path_slice(bound,pair=pair,factor_values=values,date_start=d0,
                                path_start=0,path_stop=len(plan.path_ids))
            cmp("fx_spot",diag.spot,paths.fx_spots[pair][d0:d1].T,1e-12)
            cmp("fx_log",diag.log_spot,np.log(paths.fx_spots[pair][d0:d1]).T,1e-12)
            cmp("domestic_numeraire",diag.domestic_numeraire,
                paths.numeraires[plan.currencies[0]][d0:d1].T,1e-12)
            cmp("foreign_numeraire",diag.foreign_numeraire,
                paths.numeraires[factor.base_currency][d0:d1].T,1e-12)


def native_fd(req,plan,gradient=None,*,check_paths=False):
    ops=NumericalBackend.numpy()
    bound=SparseLgmForwardCpu(plan,backend=ops) if check_paths else None
    base_paths,base_ex,base_xva=run_cross_currency_lgm(req)
    maxima={}
    if bound:
        compare_forward(plan,bound,base_paths,base_ex,base_xva,ops.array(plan.factor_values),maxima)
    base_sign=_signs(req,base_ex)
    rows=[]
    derivatives=[]
    for i,key in enumerate(plan.risk_axis.keys):
        accepted=None
        smooth=None
        attempts=[]
        # Spot units differ greatly (JPY/reporting versus GBP/reporting).
        # Begin at comparable local relative magnitude for the smaller quotes,
        # then reduce by observed signs, never resemblance to the AAD result.
        step_scale=min(1.,plan.factor_values[i]) if key.kind=="FX_SPOT" and not check_paths else 1.
        for h in (1e-6*step_scale,1e-7*step_scale,1e-8*step_scale,1e-9*step_scale):
            shifted=[]
            for direction in (1,-1):
                changed=bumped_cross_request(req,plan,i,direction*h)
                paths,ex,xva=run_cross_currency_lgm(changed)
                assert paths.path_ids==plan.path_ids and paths.grid.calendar_dates==plan.dates
                for ccy in plan.currencies:
                    np.testing.assert_array_equal(paths.rate_states[ccy],plan.rate_state(ccy))
                if bound:
                    factors=np.array(plan.factor_values);factors[i]+=direction*h
                    compare_forward(plan,bound,paths,ex,xva,ops.array(factors),maxima)
                crossed=sum(int(np.count_nonzero(a!=b)) for a,b in zip(_signs(changed,ex),base_sign,strict=True))
                shifted.append((_native_values(ex,xva),crossed))
            central=(shifted[0][0]-shifted[1][0])/(2*h)
            if smooth is None:
                smooth=central[0]
            attempts.append(dict(h=h,crossed=[shifted[0][1],shifted[1][1]],derivative=central.tolist()))
            if not any(x[1] for x in shifted):
                accepted=np.array([smooth,central[1],central[2]])
                break
        if accepted is None:
            raise ValueError(f"no native sign-stable local risk comparison for {key}: {attempts}")
        derivatives.append(accepted)
        if not check_paths:
            print(f"accepted {i+1}/{len(plan.factor_values)} {key} step={attempts[-1]['h']:.3g}", file=sys.stderr, flush=True)
        rows.append(dict(key=repr(key),attempts=attempts,accepted=accepted.tolist()))
    fd=np.array(derivatives).T
    scale=np.array([1. if k.kind=="FX_SPOT" else 1e-4 for k in plan.risk_axis.keys])
    errors=None
    if gradient is not None:
        errors=np.abs((fd-gradient)*scale)
        np.testing.assert_allclose(fd*scale,gradient*scale,atol=1e-5,rtol=1e-6)
    return fd,dict(native_base=_native_values(base_ex,base_xva).tolist(),all_path_maxima=maxima,
                   rows=rows,rate_error_per_bp=errors[:,:len(plan.zero_rates)].max(1).tolist() if errors is not None else None,
                   spot_error_per_unit=errors[:,len(plan.zero_rates):].max(1).tolist() if errors is not None else None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("proof","base","aad","native-fd"))
    parser.add_argument("--reporting",choices=("GBP","USD","EUR","CHF","JPY"),default="GBP")
    parser.add_argument("--currencies",choices=(2,3,5),type=int,default=2)
    parser.add_argument("--grid-dates",type=int,default=0)
    parser.add_argument("--paths",type=int,default=64)
    parser.add_argument("--groups",type=int,default=1)
    parser.add_argument("--date-block",type=int,default=3)
    parser.add_argument("--path-batch",type=int,default=64)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--trades",type=int,default=0,help="trim/repeat groups to exact trade count for AAD stress")
    args=parser.parse_args()
    if args.mode!="native-fd":
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    import_rss=rss()
    req=make_book(args.reporting,args.paths,args.groups,args.currencies,args.grid_dates)
    if args.trades:
        if args.trades>len(req.portfolio.trades):
            raise ValueError("choose enough groups to produce requested trade count")
        req=replace(req,portfolio=Portfolio(req.portfolio.trades[:args.trades]))
    t=perf_counter()
    p=PreparedCrossCurrencyLgm(req,date_block_size=args.date_block)
    setup=perf_counter()-t
    setup_rss=rss()
    t=perf_counter()
    risk=None
    if args.mode!="native-fd":
        risk=differentiate_sparse_lgm_xva(p,path_batch_size=args.path_batch)
        gradient=np.array([g.values for g in (risk.npv_gradient,risk.cva_gradient,risk.dva_gradient)])
    else:
        gradient=None
    if args.mode in ("proof","native-fd"):
        actual=np.load(args.compare)["gradient"] if args.compare else gradient
        fd,details=native_fd(req,p,actual,check_paths=(args.mode=="proof"))
        if gradient is None:
            gradient=fd
    elif args.mode=="base":
        # Exact independent full native base mark/profile proof without
        # an expensive all-bump comparison on a dense observation grid.
        native=run_cross_currency_lgm(req)
        maxima={}
        ops=NumericalBackend.numpy()
        compare_forward(p,SparseLgmForwardCpu(p,backend=ops),*native,ops.array(p.factor_values),maxima)
        expected=_native_values(native[1],native[2])
        np.testing.assert_allclose((risk.npv,risk.cva,risk.dva),expected,atol=1e-7,rtol=1e-12)
        details=dict(native_base=expected.tolist(),all_path_maxima=maxima)
    else:
        details={}
    elapsed=perf_counter()-t
    peak=rss()
    receipt=dict(mode=args.mode,trades=len(req.portfolio.trades),paths=len(p.path_ids),dates=len(p.dates),
                 currency_order=p.currencies,spot_pairs=[spot.definition.key.qualifier for spot in req.spots],leaves=len(p.factor_values),
                 setup_seconds=setup,elapsed=elapsed,import_rss_mib=import_rss,setup_rss_mib=setup_rss,
                 peak_rss_mib=peak,incremental_rss_mib=peak-import_rss,
                 state_sha256=sha256(p.state.array.tobytes()).hexdigest(),
                 base_fx_log_sha256=sha256(p.base_fx_log.array.tobytes()).hexdigest(),
                 first128_state_sha256=sha256(p.state.array[:,:128].tobytes()).hexdigest(),
                 first128_fx_log_sha256=sha256(p.base_fx_log.array[:,:128].tobytes()).hexdigest(),
                 risk_objectives=[risk.npv,risk.cva,risk.dva] if risk else details["native_base"],
                 graph_count=risk.graph_block_count if risk else None,
                 graph_max_estimate=max(x.estimated_peak_bytes for x in risk.date_blocks) if risk else None,
                 rate_gradients_per_bp=(gradient[:,:len(p.zero_rates)]*1e-4).tolist(),
                 spot_gradient_per_unit=gradient[:,len(p.zero_rates):].tolist(),details=details)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(receipt,indent=2))
    np.savez(args.out.with_suffix(".npz"),gradient=gradient)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("details","rate_gradients_per_bp")}|
                    {"proof_errors":{k:details.get(k) for k in ("all_path_maxima","rate_error_per_bp","spot_error_per_unit")}}),flush=True)


if __name__=="__main__":
    main()
