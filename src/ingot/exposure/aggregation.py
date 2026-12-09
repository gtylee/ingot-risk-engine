"""Exact exposure reductions, with a provable binary32 widening fast path."""
from __future__ import annotations

from struct import calcsize
from sys import getsizeof

import numpy as np

from ingot.exposure.array_storage import BlockFloat64Array
from ingot.exposure.pfe import native_pfe_order_statistic


_TEMPORARY_BUDGET_BYTES = 64 * 1024**2


def native_float32_date_batch(ntrades: int, npaths: int) -> int:
    """Limit per-net NumPy scratch to roughly 64 MiB, with one date minimum.

    Conservatively count the indexed float32 block, absolute values, mask,
    possible float64 widening scratch (17 bytes per mark), and net/reduction/
    rank temporaries (32 bytes per path/date). The immutable input and
    one-date Python fallback boxing are separate from this scratch budget.
    """
    bytes_per_date = int(npaths) * (17 * int(ntrades) + 32)
    if bytes_per_date <= 0 or ntrades <= 0 or npaths <= 0:
        raise ValueError("aggregation requires nonempty trade and path axes")
    return max(1, min(16, _TEMPORARY_BUDGET_BYTES // bytes_per_date))


def exact_binary32_dates(values: np.ndarray) -> np.ndarray:
    """Certify each [trade,path,date] block date independently.

    For a finite nonzero binary32 value with ``frexp`` exponent e, the
    value is a multiple of 2**(e-24), including subnormals. Thus every
    signed term on a date shares the lattice 2**(emin-24). The absolute
    value of *any partial sum* of at most trade_count*path_count terms is
    less than count*2**emax. If span+24+ceil(log2(count)) <= 53, all
    partial sums fit into the binary64 significand exactly, independent of
    grouping. This covers both per-path netting and positive/negative path
    sums: a subset of netted terms is still a sum of at most count original
    signed terms. All-zero dates are exact. The final division is unchanged.

    The proof applies only to explicit native-rounded binary32 inputs;
    arbitrary float64 marks and nonfinite values must not enter this route.
    """
    if values.dtype != np.float32:
        return np.zeros(values.shape[-1], dtype=bool)
    absolute = np.abs(values)
    largest = absolute.max(axis=(0, 1))
    smallest = absolute.min(axis=(0, 1), where=absolute != 0.0, initial=np.inf)
    max_exponent = np.frexp(largest)[1]
    min_exponent = np.frexp(smallest)[1]
    count = int(values.shape[0]) * int(values.shape[1])
    bits = max_exponent - min_exponent + 24 + (count - 1).bit_length()
    return np.isfinite(largest) & ((largest == 0.0) | (bits <= 53))


def _ordered_path_sums(rows) -> list[float]:
    """Preserve the original interpreter's ordered Python-float sum."""
    return [sum(path) for path in zip(*rows, strict=True)]


def _ordered_net(values: np.ndarray, offset: int) -> list[float]:
    return _ordered_path_sums(values[:, :, offset].tolist())


def _ordered_positive_negative(net: np.ndarray, npaths: int):
    return (
        np.asarray([sum(row) / npaths for row in np.maximum(net, 0.).T.tolist()]),
        np.asarray([sum(row) / npaths for row in np.maximum(-net, 0.).T.tolist()]),
    )


FLOAT64_DATE_BATCH = 16


def exposure_profile_float64_rows(rows: tuple[np.ndarray, ...], start: int, stop: int,
                                  quantile: float):
    """Reduce canonical [path,date] trade views without stacking/copying a cube.

    Block-backed cubes use the same exact float64 order as dense cubes.
    Only one date's ordered Python trade values are boxed at once, and
    only one short [path,date] net block is allocated. No delta-netting
    or rank approximation is used, even for nearly offset portfolios.
    """
    npaths = rows[0].shape[0]
    if len(rows) == 1:
        net = rows[0][:, start:stop]
    else:
        net = np.empty((npaths, stop - start), dtype=float)
        for offset, day in enumerate(range(start, stop)):
            net[:, offset] = _ordered_path_sums([row[:, day].tolist() for row in rows])
    epe, ene = _ordered_positive_negative(net, npaths)
    return epe, ene, native_pfe_order_statistic(net, quantile, path_axis=0)


def exposure_profile_float64_dense(values: np.ndarray, indices: list[int],
                                   start: int, stop: int, quantile: float):
    """Retain the original fast per-date gather for contiguous dense owners.

    NumPy indexes all selected trades at one date in C before boxing their
    ordered values. This avoids a Python indexing dispatch per trade/date
    and preserves the old contiguous cube memory-access locality. Shared
    ordered sums, clipping and PFE are unchanged.
    """
    npaths = values.shape[1]
    if len(indices) == 1:
        net = values[indices[0], :, start:stop]
    else:
        net = np.empty((npaths, stop - start), dtype=float)
        for offset, day in enumerate(range(start, stop)):
            net[:, offset] = _ordered_path_sums(values[indices, :, day].tolist())
    epe, ene = _ordered_positive_negative(net, npaths)
    return epe, ene, native_pfe_order_statistic(net, quantile, path_axis=0)


def float64_net_workspace_bytes(ntrades: int, npaths: int, ndates: int) -> int:
    """Conservative additional scratch estimate for one float64 legal net.

    Include one short net block, its clipped/partition copy, one date's
    boxed ordered rows and path sums, and the larger short-block boxed
    positive/negative reduction. Count list headers, floats and pointer
    capacity, with margin for row-view metadata. Retained profile outputs
    are accounted separately by the incremental caller. This is an owned
    data/scratch bound, not an allocator or process-RSS prediction.
    """
    if min(ntrades, npaths, ndates) < 1:
        raise ValueError("aggregation workspace requires positive axes")
    batch = min(FLOAT64_DATE_BATCH, ndates)
    list_header = getsizeof([])
    cell = getsizeof(0.) + 2 * calcsize("P")
    net = npaths * batch * 8
    # One date's trade-by-path Python lists and output path list.
    ordered = (ntrades + 1) * (list_header + npaths * cell)
    # Positive/negative reduction boxes date-major [date,path] lists,
    # with the clipped ndarray still live during tolist().
    clipped = net + batch * (list_header + npaths * cell)
    row_views = ntrades * 256
    profiles = 3 * ndates * 8
    return row_views + profiles + net + max(ordered, clipped, net)


def exposure_profile_block(values: np.ndarray, quantile: float):
    """Reduce one [trade,path,date] netting block, preserving reference bits.

    Inputs have already passed the immutable cube's finite-value check.
    Only dates with the dyadic certificate may use binary64 NumPy sums.
    Remaining dates retain the original ordered Python sums, including the
    interpreter's own compensated summation behaviour. PFE uses precisely
    the same order-statistic helper after the selected net marks are known.
    """
    ntrades, npaths, ndates = values.shape
    good = exact_binary32_dates(values)
    bad = np.flatnonzero(~good)
    if ntrades == 1:
        net = values[0]
    elif np.any(good):
        # Vectorize over the block, replacing every uncertified date below.
        # Even the largest finite binary32 terms cannot overflow binary64
        # with a physically representable cube size.
        net = np.sum(values, axis=0, dtype=np.float64)
        for offset in bad:
            net[:, offset] = _ordered_net(values, offset)
    else:
        net = np.empty((npaths, ndates), dtype=np.float64)
        for offset in range(ndates):
            net[:, offset] = _ordered_net(values, offset)

    if not np.any(good):
        epe, ene = _ordered_positive_negative(net, npaths)
    else:
        epe = np.sum(np.maximum(net, 0.), axis=0, dtype=np.float64) / npaths
        ene = np.sum(np.maximum(-net, 0.), axis=0, dtype=np.float64) / npaths
        for offset in bad:
            epe[offset] = sum(np.maximum(net[:, offset], 0.).tolist()) / npaths
            ene[offset] = sum(np.maximum(-net[:, offset], 0.).tolist()) / npaths
        # Python's positive-part sums start at integer zero. Canonicalize
        # zero explicitly, rather than depending on the reduction's zero sign.
        epe[epe == 0.] = 0.
        ene[ene == 0.] = 0.
    pfe = native_pfe_order_statistic(net, quantile, path_axis=0)
    return epe, ene, pfe


def aggregate_profile_arrays(owner, assigned_nets: tuple[str, ...], *,
                             quantile: float, netting_sets: tuple[str, ...] | None):
    """Return exact numeric profiles per selected legal net, on the stored axes."""
    npaths, ndates = owner.shape[1:]
    native_float32 = owner.dtype == np.float32
    blocked = type(owner) is BlockFloat64Array
    # Dense owners already provide the full array without copying. Block
    # owners never materialize: all aggregation uses row views instead.
    values = None if blocked else owner.array
    # Work in small date blocks: vectorized clipping/order statistics need
    # only one netting set's current [path,date] marks, never a second cube.
    result = {}
    ordered = tuple(dict.fromkeys(assigned_nets))
    if netting_sets is not None:
        if len(set(netting_sets)) != len(netting_sets) or not set(netting_sets) <= set(ordered):
            raise ValueError("selected nets must uniquely belong to the cube assignments")
        ordered = tuple(ns for ns in ordered if ns in netting_sets)
    for ns in ordered:
        inds = [i for i, value in enumerate(assigned_nets) if value == ns]
        date_batch = native_float32_date_batch(len(inds), npaths) if native_float32 else FLOAT64_DATE_BATCH
        rows = tuple(owner.row(i) for i in inds) if blocked else ()
        epe, ene, pfe = (np.empty(ndates, dtype=float) for _ in range(3))
        for start in range(0, ndates, date_batch):
            stop = min(ndates, start + date_batch)
            if native_float32:
                block = (values[inds[0]:inds[0]+1, :, start:stop] if len(inds) == 1
                         else values[inds, :, start:stop])
                epe[start:stop], ene[start:stop], pfe[start:stop] = exposure_profile_block(block, quantile)
                del block  # avoid retaining one block while allocating the next
                continue
            if blocked:
                profile = exposure_profile_float64_rows(rows, start, stop, quantile)
            else:
                profile = exposure_profile_float64_dense(values, inds, start, stop, quantile)
            epe[start:stop], ene[start:stop], pfe[start:stop] = profile
        result[ns] = epe, ene, pfe
    return result
