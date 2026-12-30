"""Price term option/IRS marks over one native paired scenario grid."""
from dataclasses import replace

import numpy as np

from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import price_exposure_heterogeneous_marks
from ingot.exposure import TradeMarkCube, deflate_marks, numeraire_paths_from_date_path
from ingot.exposure.array_storage import NativeStoredFloat32Array


def build_paired_option_marks(assembly, book, *, sticky):
    # Use the established whole-portfolio calibration; ActualDate FixingManager
    # sees the union of default and closeout dates, not just default dates.
    source = build_exposure_linear_calibrated_run(assembly.entrypoint, assembly_override=assembly)
    run = source.calibrated_run
    paths = run.generated_paths.scenarios
    if not sticky:
        run = replace(run, pricing_market=replace(
            run.pricing_market, fixing_update_dates=paths.grid.calendar_dates))
        source = replace(source, calibrated_run=run)
    marks = price_exposure_heterogeneous_marks(source)
    ids, dates = book.trade_ids, paths.grid.calendar_dates
    if set(marks) != set(ids) or marks.maturity_by_trade != book.maturities:
        raise ValueError("paired option marks differ from source trade/maturity identities")
    raw = TradeMarkCube(ids, dates, np.stack([marks[t].T for t in ids]),
                         paths.base_currency, paths.grid.model_clock, paths.path_ids, paths.identity)
    nums = numeraire_paths_from_date_path(dates, paths.numeraires[paths.measure_currency],
                                         clock_id=paths.grid.model_clock, identity=paths.identity)
    stored = deflate_marks(raw, nums)
    narrow = np.asarray(stored.values, dtype=np.float32)
    return run, raw, replace(stored, values=NativeStoredFloat32Array.from_values(
        narrow, narrow.shape, name="paired option default marks")), source.projection.model.process
