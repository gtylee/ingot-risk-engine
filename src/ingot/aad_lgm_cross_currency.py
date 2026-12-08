"""Opt-in multicurrency frozen-model LGM/FX forward and graph risk source."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from ingot.scenario_identity import ScenarioIdentity

from ingot.aad_lgm_cross_currency_plan import PreparedCrossCurrencyLgm
from ingot.aad_lgm_sparse_aad import differentiate_sparse_lgm_xva, SparseLgmXvaAadResult
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.numerical.lgm_sparse_forward import SparseLgmForwardCpu
from ingot.numerical.lgm_sparse_graph import (
    evaluate_sparse_lgm_graph_block, _date_block, sparse_graph_path_cap,
)


@dataclass(frozen=True, slots=True)
class CrossCurrencyPathSlice:
    """Graph/no-grad diagnostics for one explicit modeled pair and its numeraires."""
    crn_source_identity: ScenarioIdentity
    dates: tuple[date,...]
    path_ids: tuple[int,...]
    pair: str
    log_spot: object
    spot: object
    domestic_numeraire: object
    foreign_numeraire: object


def evaluate_cross_currency_path_slice(bound: SparseLgmForwardCpu, *, pair: str, factor_values=None,
                                       date_start: int, path_start: int,path_stop: int,
                                       graph_workspace_bytes: int=128*1024**2):
    """Exact FX drift/spot and both model numeraire diagnostics on a block."""
    if not isinstance(bound,SparseLgmForwardCpu) or not isinstance(bound.plan,PreparedCrossCurrencyLgm):
        raise TypeError("bound multicurrency LGM sparse plan required")
    p=bound.plan
    try:
        pair_index=tuple(f.pair for f in p.request.model.fx_factors).index(pair)
    except ValueError as exc:
        raise ValueError("diagnostic pair must use an explicitly modeled orientation") from exc
    if (type(path_start) is not int or type(path_stop) is not int
            or not 0<=path_start<path_stop<=len(p.path_ids)):
        raise ValueError("exact contiguous native path slice required")
    d1,block=_date_block(bound,date_start)
    factors=bound._factor_input(None,factor_values)
    if bound.backend.identity.name=="torch":
        import torch
        # Inference tensors outside the mode can fail even finite checks.
        if (isinstance(factors,torch.Tensor) and torch.is_inference(factors)
                or torch.is_inference(bound._state) or torch.is_inference(bound._rates)):
            raise ValueError("cross-currency graph diagnostics require ordinary tensors")
        if isinstance(factors,torch.Tensor) and factors.requires_grad:
            if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
                raise ValueError("cross-currency graph diagnostics require enabled autograd")
    bound.backend.validate(factors)
    if path_stop-path_start>sparse_graph_path_cap(bound,block,d1-date_start,graph_workspace_bytes):
        raise ValueError("cross-currency diagnostic exceeds the configured path/graph budget")
    logs,carry=bound._curve_logs(factors)
    fx_log=bound._fx.log_spots(carry,date_start,d1,path_start,path_stop)
    d=d1-date_start
    fx_log=fx_log[pair_index*d:(pair_index+1)*d]
    spot=bound._cpu.module.exp(fx_log)
    bound.backend.validate_positive(spot)
    domestic=bound._numeraires(logs,date_start,d1,path_start,path_stop)
    foreign=bound._fx.foreign_numeraires(logs,bound._state,pair_index,date_start,d1,path_start,path_stop)
    return CrossCurrencyPathSlice(p.scenario_identity,p.dates[date_start:d1],
        p.path_ids[path_start:path_stop],pair,
        fx_log.T,spot.T,domestic,foreign)


__all__=["CrossCurrencyLgmRequest","PreparedCrossCurrencyLgm","SparseLgmForwardCpu",
         "run_cross_currency_lgm","evaluate_sparse_lgm_graph_block","evaluate_cross_currency_path_slice",
         "differentiate_sparse_lgm_xva","SparseLgmXvaAadResult","CrossCurrencyPathSlice"]
