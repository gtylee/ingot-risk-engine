"""Build paired raw and deflated StickyDate closeout marks for linear XVA."""
from __future__ import annotations

import numpy as np

from ingot.errors import UnsupportedInputError
from ingot.exposure import TradeMarkCube, deflate_marks


def build_paired_closeout_cubes(source, trade_ids, default_raw_cube, numeraires, full_index):
    """Price supported heterogeneous trades at each source closeout date."""
    paths=source.calibrated_run.generated_paths.scenarios
    grid=source.calibrated_run.generated_paths.closeout_grid
    if grid is None or grid.mode!="StickyDate" or grid.lag.amount<=0:
        raise UnsupportedInputError("NoLag XVA requires a positive StickyDate source closeout grid")
    from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import (
        price_exposure_heterogeneous_closeout_marks,
    )
    closeout_marks,pairs=price_exposure_heterogeneous_closeout_marks(source,trade_ids)
    expected=tuple(zip(default_raw_cube.dates[1:],grid.close_out_dates,strict=True))
    if pairs!=expected or len({closeout for _,closeout in pairs})!=len(pairs):
        raise UnsupportedInputError(
            "StickyDate closeout marks must exactly cover unique source default/closeout pairs")
    values=np.empty_like(default_raw_cube.marks.array)
    values[:,:,0]=default_raw_cube.marks.array[:,:,0]
    for row,trade_id in enumerate(trade_ids):
        for date_row,(_,closeout_day) in enumerate(pairs,1):
            values[row,:,date_row]=np.asarray(
                closeout_marks[trade_id][full_index[closeout_day]],dtype=np.float32).astype(float)
    raw=TradeMarkCube(trade_ids,default_raw_cube.dates,values,paths.base_currency,
        paths.grid.model_clock,paths.path_ids,paths.identity)
    return raw,deflate_marks(raw,numeraires)


def validate_paired_closeout_cube(closeout_cube, default_cube, identity):
    """Require paired future marks to retain source axes and native float32."""
    if closeout_cube is None:
        return
    values=closeout_cube.marks.array if isinstance(closeout_cube,TradeMarkCube) else None
    if (not isinstance(closeout_cube,TradeMarkCube)
            or closeout_cube.trade_ids!=default_cube.trade_ids
            or closeout_cube.dates!=default_cube.dates
            or closeout_cube.identity!=identity
            or not np.array_equal(values[:,:,1:],values[:,:,1:].astype(np.float32))):
        raise ValueError(
            "paired closeout raw cube must preserve source trade/date axes and native float32 future marks")
