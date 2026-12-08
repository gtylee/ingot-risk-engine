"""Independent native CRN bump-and-reprice proof for saved sparse AAD gradients."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from ingot import run
from ingot.aad_lgm import prepare_lgm_xva
from tests.unit.numerical.test_lgm_xva_aad import bumped_request, native_values
from benchmark_lgm_sparse_forward import make_request


def net_signs(request, result):
    """Verify both native compensated and ordered graph legal-net signs."""
    marks=result.exposure.deflated_cube.values.array
    nets=tuple(dict.fromkeys(t.netting_set for t in request.portfolio.trades))
    signs=[]
    for net in nets:
        inds=[i for i,t in enumerate(request.portfolio.trades) if t.netting_set==net]
        ordered=marks[inds[0]]
        for i in inds[1:]:
            ordered=ordered+marks[i]
        native=np.asarray([[sum(path) for path in zip(*marks[inds,:,d].tolist(),strict=True)]
                           for d in range(marks.shape[2])]).T
        np.testing.assert_array_equal(np.sign(native),np.sign(ordered))
        signs.append(np.sign(native))
    return tuple(signs)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trades",type=int,default=20)
    parser.add_argument("--paths",type=int,default=256)
    parser.add_argument("--nodes",type=int,default=10)
    parser.add_argument("--varied",action="store_true")
    parser.add_argument("--gradient",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    request=make_request(args.trades,args.paths,args.nodes,args.varied)
    plan=prepare_lgm_xva(request)
    base=run(request)
    signs=net_signs(request,base)
    target=np.load(args.gradient)["gradient"]
    if target.shape!=(3,len(plan.risk_axis.keys)):
        raise ValueError("gradient receipt must match the three objectives and physical node axis")
    rows=[]
    t=perf_counter()
    for i,key in enumerate(plan.risk_axis.keys):
        attempts=[]
        smooth=None
        accepted=None
        for h in (1e-6,1e-7,1e-8,1e-9):
            plus,minus=(run(bumped_request(request,plan,key,b)) for b in (h,-h))
            for shifted in (plus,minus):
                assert shifted.simulation.path_ids==plan.path_ids
                assert shifted.simulation.grid.calendar_dates==plan.dates
                np.testing.assert_array_equal(shifted.simulation.rate_states[request.context.base_currency],
                                              plan.state.array)
            central=(np.asarray(native_values(plus))-np.asarray(native_values(minus)))/(2*h)*1e-4
            crossed=[sum(int(np.count_nonzero(a!=b)) for a,b in zip(net_signs(request,s),signs,strict=True))
                     for s in (plus,minus)]
            # Step selection uses only observed native sign crossings, never
            # agreement with AAD. NPV is smooth; use the original coarse step.
            if smooth is None:
                smooth=float(central[0])
            attempts.append(dict(h=h,crossed=crossed,derivative=central.tolist()))
            if not any(crossed):
                accepted=central
                break
        if accepted is None:
            raise ValueError(f"no stable native local exposure-sign branch: {key!r}")
        actual=np.asarray([smooth,accepted[1],accepted[2]])
        error=np.abs(target[:,i]-actual)
        if not np.all(error<=np.maximum(1e-5,np.abs(actual)*1e-6)):
            raise AssertionError((key,error,actual,target[:,i]))
        rows.append(dict(index=i,key=repr(key),path_sign_receipts=attempts,
                         accepted=actual.tolist(),aad=target[:,i].tolist(),error=error.tolist()))
        print(f"key {i}: stable h={h:g}, error={error}",flush=True)
    receipt=dict(seconds=perf_counter()-t,base_native=native_values(base),
                 state_sha256=sha256(plan.state.array.tobytes()).hexdigest(),
                 results=rows,max_error=np.max(np.array([r["error"] for r in rows]),axis=0).tolist())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!="results"}),flush=True)


if __name__=="__main__":
    main()
