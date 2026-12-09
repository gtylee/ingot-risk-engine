"""Reproduce ordered netting A/B, bounded adjoint and forward-only benchmarks.

This standalone harness uses reviewed private sparse block arithmetic; it
is not a new public report/valuation API and retains no full path cube.
"""
import argparse
import json
import resource
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from math import ceil

import numpy as np
import torch

from scripts.validate_cross_currency_lgm_aad import make_book
from ingot.aad_lgm_cross_currency import PreparedCrossCurrencyLgm, SparseLgmForwardCpu
from ingot.numerical.backend import NumericalBackend
from ingot.aad_lgm_sparse_aad import (
    differentiate_sparse_lgm_xva, _active_credit_rows, _reject_live_kinks,
)
from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from ingot.numerical.lgm_sparse_graph import (
    sparse_graph_path_cap, sparse_graph_bytes_per_path, evaluate_sparse_lgm_graph_block,
)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)


def digest(a):
    return sha256(np.asarray(a).tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    for n,d in (("threads",1),("paths",128),("date-block",2),("path-batch",128),
                ("graph-mib",128),("scratch-mib",64),("repeat",2),("groups",100)):
        ap.add_argument("--"+n,type=int,default=d)
    ap.add_argument("--mode",choices=("sample","full","profile","forward"),default="sample")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    import_rss=rss()
    req=make_book("USD",args.paths,args.groups,5,243)
    t=perf_counter()
    plan=PreparedCrossCurrencyLgm(req,date_block_size=args.date_block)
    setup=perf_counter()-t
    base=dict(mode=args.mode,threads=args.threads,paths=args.paths,date_block=args.date_block,
              path_batch=args.path_batch,graph_mib=args.graph_mib,scratch_mib=args.scratch_mib,
              trades=len(plan.assignments.trade_ids),dates=len(plan.dates),leaves=len(plan.factor_values),
              setup=setup,full_state=digest(plan.state.array),full_fx=digest(plan.base_fx_log.array),state_prefix=digest(plan.state.array[:,:128]),
              fx_prefix=digest(plan.base_fx_log.array[:,:128]),import_rss=import_rss,
              setup_rss=rss())
    cap_kwargs=dict(graph_workspace_bytes=args.graph_mib*1024**2)
    if args.mode=="full":
        t=perf_counter()
        v=differentiate_sparse_lgm_xva(plan,path_batch_size=args.path_batch,
             workspace_bytes=args.scratch_mib*1024**2,**cap_kwargs)
        elapsed=perf_counter()-t
        grads=np.array([v.npv_gradient.values,v.cva_gradient.values,v.dva_gradient.values])
        profile=np.array([v.raw_epe,v.raw_ene,v.deflated_epe,v.deflated_ene])
        objective=np.array([v.npv,v.cva,v.dva])
        receipt=base|dict(elapsed=elapsed,peak_rss=rss(),graphs=v.graph_block_count,
              peak_estimate=max(d.estimated_peak_bytes for d in v.date_blocks),objective=objective.tolist())
        np.savez(args.out.with_suffix(".npz"),gradient=grads,objective=objective,profiles=profile)
    elif args.mode=="forward":
        # Benchmark-only use of existing low-level sparse no-grad arithmetic.
        # Complete every legal net on each date/path block with GLOBAL N,
        # no full raw/deflated cube, no PFE and no autograd graph.
        ops=NumericalBackend.torch()
        t=perf_counter()
        bound=SparseLgmForwardCpu(plan,backend=ops,path_batch_size=args.path_batch,
                                 workspace_bytes=args.scratch_mib*1024**2)
        bind=perf_counter()-t
        nt=len(plan.assignments.trade_ids);n=args.paths;nd=len(plan.dates)
        nets=tuple(dict.fromkeys(plan.assignments.netting_sets))
        profiles=np.zeros((4,len(nets),nd))
        objective=np.zeros(3)
        graphs=0
        max_estimate=0
        t=perf_counter()
        with torch.no_grad():
            logs,carry=bound._curve_logs(bound._rates)
            for block in bound._blocks:
                d0,d1=block.start,block.stop
                dates=d1-d0
                cap=sparse_graph_path_cap(bound,block,dates,args.graph_mib*1024**2)
                for lo in range(0,n,cap):
                    hi=min(lo+cap,n)
                    paths=hi-lo
                    graphs+=1
                    max_estimate=max(max_estimate,
                        sparse_graph_bytes_per_path(bound,block,dates)*paths)
                    fx=bound._fx.spots(carry,d0,d1,lo,hi)
                    flat=torch.zeros((dates*nt,paths),dtype=torch.float64)
                    bound._block_marks(block,logs,bound._state[:,lo:hi],flat,fx)
                    raw=flat.reshape(dates,nt,paths).permute(1,2,0)
                    nums=bound._numeraires(logs,d0,d1,lo,hi)
                    v=complete_lgm_graph(plan,ops,raw,nums,lo,hi,date_start=d0)
                    objective+=np.array([ops.materialize(v.npv)[0],
                        ops.materialize(ops.sum(v.cva))[0],ops.materialize(ops.sum(v.dva))[0]])
                    for acc,profile in zip(profiles,(v.raw_epe,v.raw_ene,v.deflated_epe,v.deflated_ene),strict=True):
                        acc[:,d0:d1]+=np.asarray(ops.materialize(profile)).reshape(len(nets),dates)
                    del v,raw,flat,fx,nums,profile
        elapsed=perf_counter()-t
        receipt=base|dict(bind=bind,elapsed=elapsed,objective_including_bind=elapsed+bind,
              peak_rss=rss(),graphs=graphs,peak_graph_shape_estimate=max_estimate,
              objective=objective.tolist())
        np.savez(args.out.with_suffix(".npz"),objective=objective,profiles=profiles)
    else:
        ops=NumericalBackend.torch()
        t=perf_counter()
        bound=SparseLgmForwardCpu(plan,backend=ops,path_batch_size=args.path_batch,
                                 workspace_bytes=args.scratch_mib*1024**2)
        bind=perf_counter()-t
        def info(block):
            d=block.stop-block.start
            cap=sparse_graph_path_cap(bound,block,d,args.graph_mib*1024**2)
            nterms=sum(t.count for o in block.ordinals for t in o)
            return dict(start=block.start,stop=block.stop,cap=cap,terms=nterms,
                  bonds=block.bonds.count,forwards=block.forwards.count if block.forwards else 0,
                  bytes_per_path=sparse_graph_bytes_per_path(bound,block,d),
                  groups=sum(len(o) for o in block.ordinals))
        blocks=tuple(bound._blocks)
        sizes=[info(b) for b in blocks]
        sources={b.start:b for b in plan.blocks}
        rows=[]
        # T0 heavy/three representative complete blocks by source time.
        chosen=tuple(dict.fromkeys((0,len(blocks)//3,2*len(blocks)//3,len(blocks)-1)))
        if args.mode=="profile":
            chosen=(0,)
        net=tuple(dict.fromkeys(plan.assignments.netting_sets))
        all_grads=[]
        for i in chosen:
            b,s=blocks[i],sizes[i]
            n=min(s["cap"],args.paths)
            active=_active_credit_rows(sources[b.start],plan,net)
            def one():
                t=perf_counter();z=ops.array(plan.factor_values,requires_grad=True)
                values=evaluate_sparse_lgm_graph_block(bound,factor_values=z,date_start=b.start,
                            path_start=0,path_stop=n,**cap_kwargs)
                _reject_live_kinks(values,active)
                outputs=(values.npv,ops.sum(values.cva),ops.sum(values.dva))
                ids=[j for j,o in enumerate(outputs) if o.requires_grad]
                forward=perf_counter()-t
                grad=np.zeros((3,len(plan.factor_values)))
                t=perf_counter()
                for k,j in enumerate(ids):
                    gradient,=torch.autograd.grad(outputs[j],z,retain_graph=k<len(ids)-1)
                    grad[j]=np.asarray(ops.materialize(gradient))
                backward=perf_counter()-t
                v=np.array([ops.materialize(x)[0] for x in outputs])
                for p in (values.raw_epe,values.raw_ene,values.deflated_epe,values.deflated_ene):
                    ops.materialize(p)
                return forward,backward,grad,v
            if args.mode=="profile":
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                        record_shapes=False,profile_memory=False) as prof:
                    result=one()
                print(prof.key_averages().table(sort_by="self_cpu_time_total",row_limit=25),flush=True)
                profile_path=args.out.with_suffix(".profile.txt")
                profile_path.write_text(prof.key_averages().table(sort_by="self_cpu_time_total",row_limit=60))
                repeats=[result]
            else:
                repeats=[one() for _ in range(args.repeat)]
            all_grads.append(repeats[-1][2])
            rows.append(s|dict(actual_paths=n,forward=[r[0] for r in repeats],backward=[r[1] for r in repeats],
                 objective=repeats[-1][3].tolist()))
        receipt=base|dict(bind=bind,peak_rss=rss(),rows=rows,shapes=sizes,
             graphs=sum(ceil(args.paths/s["cap"]) for s in sizes),
             sample_elapsed=sum(x["forward"][-1]+x["backward"][-1] for x in rows),
             max_estimate=max(s["bytes_per_path"]*min(s["cap"],args.paths) for s in sizes))
        np.savez(args.out.with_suffix(".npz"),gradient=np.array(all_grads))
    args.out.write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!="shapes"}),flush=True)


if __name__=="__main__":
    main()
