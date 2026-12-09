"""Immutable incremental mark-row views and their bounded working storage."""
from __future__ import annotations

from struct import calcsize
from sys import getsizeof
from typing import TYPE_CHECKING

import numpy as np

from ingot.exposure.array_storage import BlockFloat64Array, Float64Array
from ingot.exposure.aggregation import float64_net_workspace_bytes
from ingot.exposure.kernels import TradeMarkCube, DiscountedMarkCube

if TYPE_CHECKING:
    from .native_lgm_book import SameGridMarkGeneration
    from .net_exposure import NettingXvaGeneration


def retained_cube_payload(raw: TradeMarkCube, deflated: DiscountedMarkCube) -> int:
    # Count shared row-owner identity exactly once; raw owners are already
    # retained by the authoritative mark book (not an extra raw cube).
    owners = {id(row): row for row in (*raw.marks.rows, *deflated.values.rows)}
    return sum(row.nbytes for row in owners.values())


def estimate_cube_workspace(book, previous, changed, groups, affected) -> tuple[int, int]:
    """New row bytes and conservative peak additional net-stage workspace.

    Count changed deflation rows, one temporary divide/finite-validation row,
    and affected-net bounded reduction/profile scratch, including the
    numeric arrays retained across all selected nets until conversion.
    Existing path/mark owners remain immutable inputs; no full-cube
    assembly or RSS promise.
    """
    npaths = len(book.paths.path_ids)
    ndates = len(book.paths.grid.calendar_dates)
    row_bytes = npaths * ndates * 8
    new_bytes = row_bytes * len(changed)
    row_scratch = row_bytes + row_bytes // 8 if changed else 0
    profile_bytes = 2 * len(affected) * 3 * (
        getsizeof(()) + ndates * (getsizeof(0.) + calcsize("P")))
    # Each aggregation call retains every affected net's three numeric
    # profiles until _aggregate_profile_values converts them to tuples.
    # Raw and deflated calls run sequentially, so one complete numeric
    # collection can coexist with both sets of tuple outputs. Counting all
    # arrays here (including ndarray/tuple/dictionary headers) is essential
    # for books with many small legal nets; max per-net scratch alone is not.
    if affected:
        numeric_profile_bytes = len(affected) * (
            3 * (getsizeof(np.empty(0, dtype=np.float64)) + ndates * 8)
            + getsizeof((None, None, None))) + getsizeof(groups)
        # Both output profile shells (object, attribute dict and labels)
        # plus the result mappings constructed/frozen during publication.
        # A conservative per-object allowance avoids making profile metadata
        # free on low-path, many-net workloads.
        profile_bytes += 2 * len(affected) * 512 + 4 * getsizeof(groups) + 1024
    else:
        numeric_profile_bytes = 0
    aggregate_scratch = max((float64_net_workspace_bytes(len(groups[key]), npaths, ndates)
                             for key in affected), default=0)
    # New shell/lookup metadata only when row layout changed; small constant
    # margin for Python/NumPy objects, independent of full mark data.
    rebuild = (previous is None or changed or
               previous.exposure.raw_cube.trade_ids != tuple(book.marks))
    metadata = (1024 + 256 * len(book.marks)) if rebuild else 0
    return new_bytes, new_bytes + metadata + max(
        row_scratch, profile_bytes + numeric_profile_bytes + aggregate_scratch)


def assemble_block_cubes(
    book: SameGridMarkGeneration, previous: NettingXvaGeneration | None,
    reused: tuple[str, ...],
) -> tuple[TradeMarkCube, DiscountedMarkCube, bool]:
    trade_ids = tuple(book.marks)
    paths = book.paths
    if (previous is not None and previous.exposure.raw_cube.trade_ids == trade_ids
            and len(reused) == len(trade_ids)):
        return previous.exposure.raw_cube, previous.exposure.deflated_cube, False

    old_positions = ({} if previous is None else
        {key: i for i, key in enumerate(previous.exposure.deflated_cube.trade_ids)})
    reused_set = set(reused)
    numeraire = paths.numeraires[paths.measure_currency]  # [date,path]
    deflated_rows = []
    for key in trade_ids:
        if key in reused_set:
            owner = previous.exposure.deflated_cube.values.row_owner(old_positions[key])
        else:
            raw = book.marks[key]
            # Keep owners in the original mark-book layout; the public
            # logical cube exposes a zero-copy transpose of each row.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                owner = Float64Array.from_values(np.divide(raw.array, numeraire), raw.shape,
                                                  name=f"deflated mark {key}")
        deflated_rows.append(owner)
    raw_storage = BlockFloat64Array.from_rows(tuple(book.marks.values()), transpose_rows=True)
    deflated_storage = BlockFloat64Array.from_rows(tuple(deflated_rows), transpose_rows=True)
    dates, path_ids = paths.grid.calendar_dates, paths.path_ids
    coordinates = (paths.base_currency, paths.grid.model_clock, path_ids, paths.identity)
    return (TradeMarkCube(trade_ids, dates, raw_storage, *coordinates),
            DiscountedMarkCube(trade_ids, dates, deflated_storage, *coordinates), True)
