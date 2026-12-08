"""ORE float cube serializers with explicit positive/negative stored flow depths."""
from __future__ import annotations

import csv
from io import StringIO
from xml.etree import ElementTree as ET
from typing import Mapping

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments
from .ore_cube import _stored_matrix


def _matrix(cube: DiscountedMarkCube, flow_depths: np.ndarray) -> np.ndarray:
    marks = _stored_matrix(cube)
    flows = np.asarray(flow_depths, dtype=float)
    if (flows.shape != (*marks.shape,2) or not np.isfinite(flows).all()
            or not np.array_equal(flows, flows.astype(np.float32))
            or np.any(flows[...,0]<0.) or np.any(flows[...,1]>0.)
            or np.any(flows[:,:,0,:]!=0.) or np.any(flows[:,:,-1,:]!=0.)):
        raise ValueError('stored ORE flow depths must be signed float32 on the exact trade/path/date grid')
    return np.concatenate((marks[...,None],flows),axis=-1)


def render_ore_cube_with_flows(cube: DiscountedMarkCube, flow_depths: np.ndarray, *,
                               scenario_generator_xml: str) -> str:
    """Sparse depth-three native cube: NPV, positive and negative future flows."""
    values = _matrix(cube,flow_depths)
    if (ET.fromstring(scenario_generator_xml).tag != 'Simulation' or '\n' in scenario_generator_xml):
        raise ValueError('one source-resolved scenario generator XML line required')
    out=StringIO(newline='')
    out.write('\n'.join((
        f'# asof       : {cube.dates[0].isoformat()}', f'# numIds     : {len(cube.trade_ids)}',
        f'# numDates   : {len(cube.dates)-1}', f'# samples    : {len(cube.path_ids)}',
        '# depth      : 3','# usesDblPrc : false','# dates      : ',
        *(f'# {day.isoformat()}' for day in cube.dates[1:]),'# ids        : ',
        *(f'# {trade}' for trade in cube.trade_ids), f'# scenGenDta : {scenario_generator_xml}',
        '# storeFlows : true','# storeCrSt  : 0','#id,date,sample,depth,value'))+'\n')
    for t in range(len(cube.trade_ids)):
        out.write(f'{t},0,0,0,{values[t,0,0,0]:.9g}\n')
        for d in range(1,len(cube.dates)):
            for p in cube.path_ids:
                for depth,value in enumerate(values[t,p,d]):
                    if value!=0.:
                        out.write(f'{t},{d},{p},{depth},{value:.9g}\n')
    return out.getvalue()


def render_ore_cube_flow_reports(cube: DiscountedMarkCube, assignments: NettingAssignments,
                                 flow_depths: np.ndarray, *,
                                 netting_values: Mapping[str,np.ndarray]) -> tuple[str,str]:
    """Native raw and netted cube CSV; caller supplies actual netting exposure."""
    values=_matrix(cube,flow_depths)
    if assignments.trade_ids!=cube.trade_ids or set(netting_values)!=set(assignments.netting_sets):
        raise ValueError('stored cube netting identities differ')
    nets=tuple(sorted(netting_values))
    def render(ids,labels,mat):
        out=StringIO(newline='');w=csv.writer(out,lineterminator='\n')
        w.writerow(('#Id','NettingSet','DateIndex','Date','Sample','Depth','Value'))
        for t,(name,label) in enumerate(zip(ids,labels,strict=True)):
            w.writerow((name,label,0,cube.dates[0].isoformat(),0,0,f'{mat[t,0,0,0]:.4f}'))
        for t,(name,label) in enumerate(zip(ids,labels,strict=True)):
            for d,day in enumerate(cube.dates[1:],1):
                for p in cube.path_ids:
                    for depth,value in enumerate(mat[t,p,d]):
                        w.writerow((name,label,d,day.isoformat(),p+1,depth,f'{value:.4f}'))
        return out.getvalue()
    net_values=np.stack([np.asarray(netting_values[key],dtype=np.float32) for key in nets])
    if net_values.shape != (len(nets),len(cube.path_ids),len(cube.dates)) or not np.isfinite(net_values).all():
        raise ValueError('net cube values must be finite [netting,path,date]')
    return render(cube.trade_ids,assignments.netting_sets,values), render(nets,('',)*len(nets),net_values[...,None])
