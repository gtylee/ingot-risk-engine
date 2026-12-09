"""Backend-neutral ordered prefix evaluation for compounded ON sparse rates."""
from __future__ import annotations


def compounded_rate_rows(cpu, block, bonds, simple_forwards, paths):
    """Append compounded rate rows without detaching any released fixing.

    Every independently evaluated block owns a topologically ordered prefix
    DAG. Its roots contain only published source history. Daily future
    observations are graph-bearing simple forward rows evaluated on their
    own event state; no cross-block tensor cache retains a previous graph.
    """
    if not block.compounded_rates:
        return simple_forwards
    # Unbind once: repeated scalar-axis selects create many avoidable backward
    # nodes. The ordered multiplication itself is unchanged.
    simple_rows = (() if simple_forwards is None else
                   tuple(simple_forwards.unbind(dim=0)) if cpu.torch else tuple(simple_forwards))
    bond_rows = tuple(bonds.unbind(dim=0)) if cpu.torch else tuple(bonds)
    prefix=[]
    for node in block.compound_prefixes:
        if node.initial is not None:
            value=(cpu.module.full((paths,),node.initial,dtype=cpu.module.float64,device="cpu")
                   if cpu.torch else cpu.module.full((paths,),node.initial,dtype=cpu.module.float64))
        else:
            value=prefix[node.previous]*(1.+simple_rows[node.forward]*node.weight)
        prefix.append(value)
    rates=[]
    for row in block.compounded_rates:
        remaining=(1. if row.remaining_start_bond is None else
                   bond_rows[row.remaining_start_bond]/bond_rows[row.remaining_end_bond])
        rates.append((prefix[row.prefix]*remaining-1.)/row.rate_accrual)
    if cpu.torch:
        result=cpu.module.stack(rates,dim=0)
        return result if simple_forwards is None else cpu.module.cat((simple_forwards,result),dim=0)
    result=cpu.module.stack(rates,axis=0)
    return result if simple_forwards is None else cpu.module.concatenate((simple_forwards,result),axis=0)


def compound_workspace_rows(block, *, autograd=False):
    """Conservative count of retained prefix/rate path-vector intermediates."""
    if block is None:
        return 0
    p,r=len(block.compound_prefixes),len(block.compounded_rates)
    return (7*p+9*r) if autograd else (4*p+5*r)
