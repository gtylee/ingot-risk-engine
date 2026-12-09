"""Research-only same-book comparison of the NumPy proposals on the legacy POC.

The older latent unit-ball factors are not a physical RiskFactorRegistry and
must not be presented as the new production StressDomain. This small adapter
tests the shared proposal/fitting/adaptation algorithm only, using actual
native callable/convertible marks from a separately supplied POC checkout.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

import numpy as np

from ingot.stress.search_policy import StressSearchPolicy, _proxy, _rng


class ResearchBall:
    dimension=24
    anchor=np.zeros(dimension)
    domain=SimpleNamespace(factor_keys=tuple(range(dimension)),contains=lambda x:np.linalg.norm(x)<=1.)

    def latent(self,points):
        return np.atleast_2d(points)

    def ray(self,direction,fraction=1.):
        length=float(np.linalg.norm(direction))
        if length==0.:
            return None
        return tuple(np.asarray(direction)/length*fraction)

    def interpolate(self,first,last,fraction):
        point=np.asarray(first)+fraction*(np.asarray(last)-np.asarray(first))
        return tuple(point) if np.linalg.norm(point)<=1.+1e-12 else None


@dataclass(frozen=True)
class ResearchEvaluation:
    coordinates: tuple
    loss: float


class ResearchLedger:
    def __init__(self,exact):
        self.exact=exact
        self.marks=[]
    def mark(self,stage,point,proposed_by=None):
        old=self.exact.count
        row=self.exact.mark(point)
        if self.exact.count==old:
            return None
        value=ResearchEvaluation(row.x,row.loss)
        self.marks.append(dict(stage=stage,coordinates=row.x,loss=row.loss,proposed_by=proposed_by))
        return value
    def best(self):
        row=self.exact.best()
        return ResearchEvaluation(row.x,row.loss)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-poc",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.legacy_poc/"scripts"))
    from bond_stress_highdim_domain import make_large_book, ExactLedger
    from benchmark_bond_stress_dimension_ladder import source_receipt
    from benchmark_bond_stress_cheap_proxy import fine_candidates
    start=perf_counter()
    book=make_large_book(); exact=ExactLedger(book,24)
    source=source_receipt(book,exact)
    ledger=ResearchLedger(exact)
    policy=StressSearchPolicy(proposal_count=2048)
    diagnostics=[]
    _proxy(ledger,ResearchBall(),policy,_rng(policy.seed),diagnostics)
    elapsed=perf_counter()-start
    fine=fine_candidates(exact,exact)
    result=dict(scope="research latent unit ball only; no claim of compiled physical StressDomain integration",
        source_identity=source["source_identity"],base_trade_value_digest=source["base_trade_value_digest"],
        coarse_base_pv=exact.base_pv,selected_proxy=diagnostics[0].name,
        coarse_exact_count=exact.count+1,coarse_best_loss=exact.best().loss,
        coarse_wall_seconds=elapsed,fine=fine,total_exact_count=exact.count+1+fine["fresh_exact_calls"],
        all_wall_seconds=elapsed+fine["wall_seconds"],marks=ledger.marks,
        holdout=[dict(name=row.name,max_abs=row.heldout_max_absolute_error,rmse=row.heldout_rmse) for row in diagnostics])
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(f"Actual {len(book.groups)} bonds: {result['total_exact_count']} total marks; "
          f"fine €{fine['best']['loss']:,.2f}; all {result['all_wall_seconds']:.2f}s; {result['source_identity']}",flush=True)


if __name__=="__main__":
    main()
