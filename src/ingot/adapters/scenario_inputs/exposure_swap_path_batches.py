"""Bounded-workspace linear swap pricing on exact, already simulated path slices."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np

from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import TradeMarkCube, DiscountedMarkCube
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.simulation.path_slices import ParentBoundPathSlice


# Full output cubes remain materialized on this initial scope. Limit the
# per-batch pricing workspace separately from those unavoidable result arrays.
DEFAULT_SWAP_PATH_BATCH_SIZE = 2048
_DEFAULT_RAW_SLAB_BYTES = 320 * 1024 * 1024


def default_swap_path_batch_size(trades: int, dates: int) -> int:
    """Bound raw pricing slab geometry; full public output cubes are additional."""
    if type(trades) is not int or type(dates) is not int or trades <= 0 or dates <= 0:
        raise ValueError("path batching requires positive trade and date counts")
    return max(1, min(DEFAULT_SWAP_PATH_BATCH_SIZE, _DEFAULT_RAW_SLAB_BYTES // (trades * dates * 8)))


def _slice_market_run(parent: ExposureCCSLgmRun, start: int, stop: int) -> ExposureCCSLgmRun:
    selected = ParentBoundPathSlice.from_parent(parent.generated_paths.scenarios, start, stop)
    generated = replace(parent.generated_paths, scenarios=selected.paths)
    pricing = replace(parent.pricing_market, paths=selected.paths)
    pricing._moving_curve.reuse_source_geometry(parent.pricing_market._moving_curve)
    return ExposureCCSLgmRun(generated, pricing)


def _check_marks(marks: ExposureLinearPortfolioMarks, market_run: ExposureCCSLgmRun,
                 trade_ids, maturities) -> None:
    paths = market_run.generated_paths.scenarios
    if (marks.identity != paths.identity or marks.dates != paths.grid.calendar_dates
            or marks.model_spec_fingerprint != paths.model_spec_fingerprint
            or set(marks) != set(trade_ids) or dict(marks.maturity_by_trade) != dict(maturities)):
        raise UnsupportedInputError("batched swap marks differ from selected source trade/path identities")


def price_batched_swap_marks(assembly, market_run: ExposureCCSLgmRun, book, *,
                             path_batch_size: int,
                             price: Callable) -> tuple[ExposureLinearPortfolioMarks, TradeMarkCube, DiscountedMarkCube]:
    """Price exact full-grid path slabs, deflate once, and store native cube values.

    This route is expressly for the source CCS/IRS portfolio. The complete
    source simulation is unchanged; each chunk prices the original trades,
    independently on every path in the chunk. Global reporting and exposure
    aggregation consume the fully populated parent cube, not batch metrics.
    """
    parent = market_run.generated_paths.scenarios
    total, dates, ids = len(parent.path_ids), parent.grid.calendar_dates, book.trade_ids
    if (type(path_batch_size) is not int or path_batch_size <= 0
            or not ids or not dates):
        raise ValueError("path batching requires a positive size and nonempty source axes")
    if parent.path_ids != tuple(range(total)):
        raise UnsupportedInputError("batched source swap paths must retain ordered global sample IDs")
    shape = (len(ids), total, len(dates))
    # One final full array per public result, with only a bounded slice live
    # during trade pricing. Freeze each output separately and release its
    # mutable builder buffer; the raw portfolio views share the raw cube.
    data = np.empty(shape, dtype=np.float64)
    stored = np.empty(shape, dtype=np.float32)
    source_numeraires = parent.numeraires[parent.measure_currency]
    for start in range(0, total, path_batch_size):
        stop = min(start + path_batch_size, total)
        child = market_run if start == 0 and stop == total else _slice_market_run(market_run, start, stop)
        marks = price(assembly, child, book)
        _check_marks(marks, child, ids, book.maturities)
        nums = source_numeraires[:, start:stop]
        for index, trade in enumerate(ids):
            values = marks[trade]
            data[index, start:stop, :] = values.T
            # Perform the exact same double-precision division as the
            # canonical exposure cube, then round at native float32 storage.
            deflated = np.divide(values, nums)
            if not np.isfinite(deflated).all():
                raise UnsupportedInputError("batched exposure deflation produced nonfinite values")
            narrowed = deflated.T.astype(np.float32)
            if not np.isfinite(narrowed).all():
                raise UnsupportedInputError("native float32 stored marks overflowed")
            stored[index, start:stop, :] = narrowed
        del values, deflated, narrowed, marks, child, nums
    # This checks all global paths, not merely t0 consistency inside a batch.
    for index, _trade in enumerate(ids):
        t0 = data[index, :, 0]
        if not np.allclose(t0, t0[0], rtol=0.0, atol=1e-8):
            raise UnsupportedInputError("CCS time-zero NPV must be path-independent")
    # A t0 view would otherwise keep the entire builder alive during freezing.
    del t0
    axes = (parent.measure_currency, parent.grid.model_clock, parent.path_ids, parent.identity)
    raw_cube = TradeMarkCube(ids, dates, data, *axes)
    del data
    stored_cube = DiscountedMarkCube(ids, dates, NativeStoredFloat32Array.from_values(
        stored, shape, name="native stored marks"), *axes)
    del stored
    raw_marks = ExposureLinearPortfolioMarks.from_raw_cube(
        raw_cube, book.maturities, parent.model_spec_fingerprint)
    return raw_marks, raw_cube, stored_cube
