"""Exact exposure reductions, with a provable binary32 widening fast path."""
from __future__ import annotations

import numpy as np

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


def _ordered_net(values: np.ndarray, offset: int) -> list[float]:
    """Preserve the original ordered Python-float sum on this date."""
    rows = values[:, :, offset].tolist()
    return [sum(path) for path in zip(*rows, strict=True)]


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
        epe = np.asarray([sum(row) / npaths for row in np.maximum(net, 0.).T.tolist()])
        ene = np.asarray([sum(row) / npaths for row in np.maximum(-net, 0.).T.tolist()])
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
