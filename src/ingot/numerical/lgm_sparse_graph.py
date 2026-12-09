"""Graph-preserving sparse LGM date/path blocks, CPU float64 only."""
from __future__ import annotations

from ingot.numerical.lgm_aad_graph import complete_lgm_graph
from ingot.numerical.lgm_sparse_forward import SparseLgmForwardCpu
from ingot.numerical.overnight_compound_graph import compound_workspace_rows


def sparse_graph_bytes_per_path(bound, block, date_count):
    """Conservative saved-tensor/working-shape estimate, not RSS accounting.

    Includes retained coupon gather values, bond/forward intermediates, raw
    and deflated block arrays, exposure/gradient buffers. Immutable maps,
    full CRNs, library allocator and autograd metadata are not included.
    """
    trades=len(bound.plan.assignments.trade_ids)
    nets=len(set(bound.plan.assignments.netting_sets))
    targets=trades*date_count
    if block is None:
        bonds=forwards=terms=0
    else:
        bonds=block.bonds.count
        forwards=block.forwards.count if block.forwards is not None else 0
        terms=sum(term.count for ordinal in block.ordinals for term in ordinal)
    converted=(sum(term.count for ordinal in block.ordinals for term in ordinal
                   if term.conversion_rows is not None) if block is not None else 0)
    fx_shapes=(4*converted+8*bound._fx.count*date_count) if bound._fx is not None else 0
    return 8*(7*bonds+7*forwards+6*terms+compound_workspace_rows(block,autograd=True)+8*targets+8*nets*date_count+fx_shapes)


def sparse_graph_path_cap(bound,block,date_count,graph_workspace_bytes):
    if type(graph_workspace_bytes) is not int or graph_workspace_bytes<1024**2:
        raise ValueError("graph workspace estimate must be at least 1 MiB")
    per_path=sparse_graph_bytes_per_path(bound,block,date_count)
    cap=graph_workspace_bytes//per_path
    if cap<1:
        raise ValueError("one date/path graph exceeds the estimated workspace; choose smaller date blocks")
    if block is not None:
        f=block.forwards
        native_scratch=8*(5*block.bonds.count+4*(f.count if f is not None else 0)+compound_workspace_rows(block)+
                          (3*bound._fx.count*date_count if bound._fx is not None else 0))
        scratch_cap=(bound.workspace_bytes//2)//max(1,native_scratch)
        if scratch_cap<1:
            raise ValueError("one date/path graph exceeds sparse pricing scratch")
        cap=min(cap,scratch_cap)
    return min(cap,bound.path_batch_size or len(bound.plan.path_ids))


def _date_block(bound,date_start):
    p=bound.plan
    if (type(date_start) is not int or not 0<=date_start<len(p.dates)
            or date_start%p.date_block_size):
        raise ValueError("date start must be an exact prepared sparse block boundary")
    stop=min(date_start+p.date_block_size,len(p.dates))
    block=next((b for b in bound._blocks if b.start==date_start),None)
    if block is not None and block.stop!=stop:
        raise ValueError("prepared sparse date range differs from source grid")
    return stop,block


def evaluate_sparse_lgm_graph_block(bound: SparseLgmForwardCpu, *, zero_rates=None,
                                    factor_values=None, date_start: int, path_start: int, path_stop: int,
                                    graph_workspace_bytes: int=128*1024**2):
    """One complete trade/net/date block on contiguous paths, with a global N.

    The output is deliberately graph-bearing; callers must release it before
    moving to the next block. The normal Stage A evaluator remains no-grad.
    """
    if not isinstance(bound,SparseLgmForwardCpu) or bound.backend.identity.name!="torch":
        raise TypeError("a prepared CPU Torch sparse evaluator is required")
    import torch
    if torch.is_inference_mode_enabled():
        raise ValueError("sparse graph evaluation does not support torch.inference_mode")
    ops=bound.backend
    if zero_rates is None and factor_values is None:
        raise ValueError("explicit graph-bearing physical factor vector required")
    factors=bound._factor_input(zero_rates,factor_values)
    # Check inference tensors before the ordinary finite/grad validation:
    # some Torch finite checks themselves cannot operate on inference leaves.
    if ((isinstance(factors,torch.Tensor) and torch.is_inference(factors))
            or torch.is_inference(bound._state) or torch.is_inference(bound._rates)):
        raise ValueError("sparse graph inputs and bound maps must not be inference tensors")
    ops.validate(factors,requires_grad=True)
    if not torch.is_grad_enabled():
        raise ValueError("graph block evaluation requires enabled autograd")
    p=bound.plan
    if (type(path_start) is not int or type(path_stop) is not int
            or not 0<=path_start<path_stop<=len(p.path_ids)):
        raise ValueError("nonempty contiguous prepared path range required")
    date_stop,block=_date_block(bound,date_start)
    dates=date_stop-date_start
    paths=path_stop-path_start
    if paths>sparse_graph_path_cap(bound,block,dates,graph_workspace_bytes):
        raise ValueError("graph path slab exceeds configured workspace/path budget")
    logs,carry=bound._curve_logs(factors)
    fx_spots=(bound._fx.spots(carry,date_start,date_stop,path_start,path_stop)
              if bound._fx is not None else None)
    trades=len(p.assignments.trade_ids)
    flat=torch.zeros((dates*trades,paths),dtype=torch.float64,device="cpu")
    if block is not None:
        states=bound._state[:,path_start:path_stop]
        for term,lo,hi,value in bound._block_values(block,logs,states,paths,fx_spots):
            targets=term.target[lo:hi]
            # Functional read/add/write on UNIQUE targets; no unordered
            # repeated-index accumulation and no mutation of graph values.
            if term.target_start is not None:
                left,right=term.target_start+lo,term.target_start+hi
                flat=torch.cat((flat[:left],flat[left:right]+value,flat[right:]),dim=0)
            else:
                flat=flat.index_copy(0,targets,flat.index_select(0,targets)+value)
        ops.validate(flat)
    raw=flat.reshape(dates,trades,paths).permute(1,2,0)
    numeraires=bound._numeraires(logs,date_start,date_stop,path_start,path_stop)
    result=complete_lgm_graph(p,ops,raw,numeraires,path_start,path_stop,date_start=date_start)
    # t0 is smooth NPV and must be graph-bearing; later blocks have no NPV
    # contribution. Do not silently interpret a detached live CVA/DVA as a
    # legitimate constant objective when choosing which gradients to compute.
    if bool(result.npv.requires_grad)!=(date_start==0):
        raise RuntimeError("sparse initial NPV graph does not match the t0 block")
    if block is not None:
        source=next(b for b in p.blocks if b.start==date_start)
        first=source.ordinals[0]
        live_non_t0=any(date_start+t.target//trades>0 for t in (*first.constants,*first.floating))
        if live_non_t0 and (not result.cva.requires_grad or not result.dva.requires_grad):
            raise RuntimeError("live sparse credit objective unexpectedly lost its rate graph")
    return result
