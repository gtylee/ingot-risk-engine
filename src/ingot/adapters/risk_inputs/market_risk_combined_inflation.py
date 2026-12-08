"""Join source-proven inflation helper columns to the common par universe."""
from __future__ import annotations

from math import isfinite
from typing import Mapping

import numpy as np

from ingot.adapters.risk_inputs.market_risk_combined_types import (
    CombinedParBlockEvidence, CombinedParMatrix, CombinedRiskAxis, CombinedRiskTrade,
)
from ingot.adapters.risk_inputs.ore_market_risk_inflation import MarketRiskInflationValuation
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.types import UnsupportedSensitivityError


def merge_source_inflation_par_matrix(base: CombinedParMatrix, inflation: MarketRiskInflationValuation,
                                       axes: Mapping[RiskFactorKey, CombinedRiskAxis],
                                       source_sha256: Mapping[str,str]) -> CombinedParMatrix:
    """Preserve existing helper columns and add only proven new dependencies.

    The nominal subset already used by the inflation helpers must match the
    original rate/equity closure on every shared entry, including par values.
    A newly introduced raw axis cannot change an existing column. For new
    columns the inflation adapter supplies exact helper dependency sets from
    source inputs (not data-driven inference). Merge the resulting connected
    graph of helper blocks, retaining their dependency evidence.
    """
    if dict(inflation.source_sha256)!=dict(source_sha256):
        raise UnsupportedSensitivityError("inflation and mixed source identities differ")
    local=inflation.par
    if base.raw_keys!=base.par_keys or local.raw_keys!=local.par_keys:
        raise UnsupportedSensitivityError("inflation extension requires matching semantic raw/par axes")
    shared=tuple(key for key in local.raw_keys if key in set(base.raw_keys))
    new=tuple(key for key in local.raw_keys if key not in set(base.raw_keys))
    if not shared or not new or not set(local.raw_keys)<=axes.keys():
        raise UnsupportedSensitivityError("inflation helper closure has missing shared or published new axes")
    base_index={key:i for i,key in enumerate(base.raw_keys)}
    local_index={key:i for i,key in enumerate(local.raw_keys)}
    lhs=np.asarray(base.values);rhs=np.asarray(local.values)
    shared_base=[base_index[k] for k in shared];shared_local=[local_index[k] for k in shared]
    new_local=[local_index[k] for k in new]
    if (not np.allclose(lhs[np.ix_(shared_base,shared_base)],rhs[np.ix_(shared_local,shared_local)],rtol=0,atol=5e-12)
            or any(abs(base.par_rates[k]-local.par_rates[k])>5e-12 for k in shared)
            or np.any(rhs[np.ix_(new_local,shared_local)]!=0.)):
        raise UnsupportedSensitivityError("inflation nominal helper overlap or previous source independence differs")
    if any(axes[s.key].shift != s for s in local.shifts):
        raise UnsupportedSensitivityError("inflation helper shift axes differ from common raw receipt")
    dependency_by_key={}
    for dep in local.dependencies:
        if (not dep.proof or not set(dep.raw_keys)<=set(local.raw_keys)
                or any(k in dependency_by_key for k in dep.par_keys)):
            raise UnsupportedSensitivityError("inflation par dependency ownership is ambiguous")
        for key in dep.par_keys: dependency_by_key[key]=dep
    if set(dependency_by_key)!=set(local.par_keys):
        raise UnsupportedSensitivityError("inflation source helper columns lack dependency evidence")
    for key in new:
        dep=dependency_by_key[key]
        column=local_index[key]
        if (any(rhs[i,column]!=0. for i,k in enumerate(local.raw_keys) if k not in dep.raw_keys)
                or key.kind not in {"INDEX_CURVE","ZERO_INFLATION_CURVE","YOY_INFLATION_CURVE"}):
            raise UnsupportedSensitivityError("new inflation helper column has unproved source dependency")
    keys=base.raw_keys+new
    index={key:i for i,key in enumerate(keys)}
    matrix=np.zeros((len(keys),len(keys)),dtype=float)
    size=len(base.raw_keys);matrix[:size,:size]=lhs
    for key in new:
        col=index[key];source_col=local_index[key]
        for raw in dependency_by_key[key].raw_keys:
            matrix[index[raw],col]=rhs[local_index[raw],source_col]
    # For existing columns, require all rows omitted from the local inflation
    # slice to be irrelevant to the local helper, rather than overwrite them.
    for key in shared:
        dep=dependency_by_key[key]
        col=base_index[key]
        if any(lhs[i,col]!=0. for i,raw in enumerate(base.raw_keys) if raw not in dep.raw_keys):
            raise UnsupportedSensitivityError("inflation shared nominal helper omits a coupled raw dependency")
    # Directed rate→inflation columns connect previously independent
    # components; zero-coupon inflation quotes may have their own component.
    blocks=[(set(b.keys),[b.scope],[b.dependency_proof]) for b in base.blocks]
    blocks.extend(({key},[],[]) for key in new)
    for dep in local.dependencies:
        if not set(dep.par_keys)&set(new): continue
        required=set(dep.par_keys)|set(dep.raw_keys)
        joined=[item for item in blocks if item[0]&required]
        remaining=[item for item in blocks if not item[0]&required]
        joined_keys=set().union(*(item[0] for item in joined))
        evidence=[proof for item in joined for proof in item[2]]+[dep.proof]
        names=[name for item in joined for name in item[1]]+["inflation_nominal_helpers"]
        remaining.append((joined_keys,names,evidence));blocks=remaining
    order={key:i for i,key in enumerate(keys)}
    evidence=tuple(CombinedParBlockEvidence(
        "+".join(dict.fromkeys(names)),tuple(k for k in keys if k in component),"; ".join(dict.fromkeys(proofs)))
        for component,names,proofs in sorted(blocks,key=lambda x:min(order[k] for k in x[0])))
    rates={**base.par_rates,**{key:local.par_rates[key] for key in new}}
    return CombinedParMatrix(keys,keys,tuple(tuple(float(v) for v in row) for row in matrix),rates,
        tuple(axes[k].shift for k in keys),evidence)


def verify_common_par_trade_equations(matrix: CombinedParMatrix, trades: tuple[CombinedRiskTrade,...]) -> float:
    """Verify all local par contributions satisfy the enlarged source matrix.

    Non-local par axes have zero gradient under the source product scopes;
    no additional reported P&L is manufactured here. This check detects a
    contribution whose local solve would change after adding previously
    omitted helper dependencies.
    """
    keys=matrix.raw_keys
    step=np.asarray([s.size for s in matrix.shifts]);numeric=np.asarray(matrix.values)
    maximum=0.
    for trade in trades:
        raw={f.shift.key:f.delta_pnl/f.target_shift for f in trade.repricing.factors if f.shift.key in set(keys)}
        target=np.asarray([raw.get(key,0.) for key in keys])
        derivatives=np.asarray([trade.par_deltas.get(key,0.) for key in keys])/step
        difference=np.abs(numeric@derivatives-target)
        residual=float(np.max(difference*step))
        # Test the residual in actual shift P&L units, rather than absolute
        # derivatives that can be billions for a large-notional contract.
        # Also bound normwise backward error to numerical linear-solve scale.
        scale=np.linalg.norm(numeric,np.inf)*np.linalg.norm(derivatives,np.inf)+np.linalg.norm(target,np.inf)
        backward=float(np.max(difference))/max(float(scale),1.)
        if not isfinite(residual) or residual>1e-8 or backward>1e-12:
            raise UnsupportedSensitivityError(f"trade {trade.trade_id} local par solve disagrees with common matrix: {residual:g}")
        maximum=max(maximum,residual)
    return maximum
