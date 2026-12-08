"""Development benchmark, original and bounded sparse fixed-CRN LGM adjoints."""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

START=perf_counter()
import numpy as np

from benchmark_lgm_sparse_forward import make_request
from ingot.aad_lgm import prepare_lgm_xva,differentiate_lgm_xva


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("original","sparse"))
    parser.add_argument("--trades",type=int,default=100)
    parser.add_argument("--paths",type=int,default=1024)
    parser.add_argument("--nodes",type=int,default=25)
    parser.add_argument("--varied",action="store_true")
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--date-block",type=int,default=4)
    parser.add_argument("--path-batch",type=int,default=512)
    parser.add_argument("--workspace",type=int,default=64)
    parser.add_argument("--graph-workspace",type=int,default=128)
    parser.add_argument("--repeat",type=int,default=2)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    import_time=perf_counter()-START
    import_rss=rss()
    request=make_request(args.trades,args.paths,args.nodes,args.varied)
    t=perf_counter()
    if args.mode=="original":
        plan=prepare_lgm_xva(request)
    else:
        from ingot.aad_lgm_sparse import PreparedSparseLgmForward,differentiate_sparse_lgm_xva
        plan=PreparedSparseLgmForward(request,date_block_size=args.date_block)
    setup=perf_counter()-t
    setup_rss=rss()
    times=[]
    for i in range(args.repeat):
        gc.collect()
        t=perf_counter()
        if args.mode=="original":
            result=differentiate_lgm_xva(plan,path_batch_size=args.path_batch)
        else:
            result=differentiate_sparse_lgm_xva(plan,path_batch_size=args.path_batch,
                    workspace_bytes=args.workspace*1024**2,graph_workspace_bytes=args.graph_workspace*1024**2)
        times.append(perf_counter()-t)
        if i<args.repeat-1:
            del result
    peak=rss()
    output={"npv":np.asarray(result.npv),"cva":np.asarray(result.cva_by_netting),
            "dva":np.asarray(result.dva_by_netting),
            **{name:np.asarray(getattr(result,name)) for name in ("raw_epe","raw_ene","deflated_epe","deflated_ene")},
            "gradient":np.array((result.npv_delta_per_bp,result.cva_delta_per_bp,result.dva_delta_per_bp))}
    diffs={}
    if args.compare:
        with np.load(args.compare) as other:
            for name,value in output.items():
                if name in other:
                    diffs[name]=float(np.max(np.abs(value-other[name])))
                    np.testing.assert_allclose(value,other[name],atol=1e-7 if name!="gradient" else 1e-8,rtol=1e-12)
    receipt=dict(mode=args.mode,trades=args.trades,paths=args.paths,nodes=args.nodes,
                 dates=len(plan.dates),varied=args.varied,threads=args.threads,date_block=args.date_block,
                 path_batch=args.path_batch,workspace=args.workspace,graph_workspace=args.graph_workspace,
                 import_seconds=import_time,setup_seconds=setup,seconds=times,warm_median=median(times[1:] or times),
                 import_peak_mib=import_rss,setup_peak_mib=setup_rss,rss_mib=peak,incremental_rss_mib=peak-import_rss,
                 n_path_slabs=result.slab_count,graph_block_count=getattr(result,"graph_block_count",result.slab_count),
                 estimated_graph_max_bytes=max((r.estimated_peak_bytes for r in getattr(result,"date_blocks",())),default=None),
                 objectives={name:output[name].tolist() for name in ("npv","cva","dva")},
                 diff=diffs,state_sha256=sha256(plan.state.array.tobytes()).hexdigest(),
                 scenario_identity=repr(plan.scenario_identity),torch=torch.__version__,numpy=np.__version__)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(receipt,indent=2))
    np.savez(args.out.with_suffix(".npz"),**output)
    print(json.dumps({k:v for k,v in receipt.items() if k!="scenario_identity"}),flush=True)


if __name__=="__main__":
    main()
