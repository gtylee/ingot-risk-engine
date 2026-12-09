"""Verified reuse of exact immutable compression audit coefficient groups."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum

import numpy as np


def _grouped_rows(audit, bucket_count):
    members = audit.bucket_ids
    if not len(members) or int(members.max()) >= bucket_count:
        raise ValueError("incremental audit references a nonexistent contractual bucket")
    counts = np.bincount(members, minlength=bucket_count)
    if not counts.all():
        raise ValueError("every incremental contractual bucket requires source rows")
    order = np.argsort(members, kind="stable")
    bounds = np.concatenate(([0], np.cumsum(counts)))
    return audit.constants[order], audit.rate_slopes[order], bounds


def _same_rows(a, b):
    """Compare ordered binary64 contributions, including signed zeros."""
    return len(a) == len(b) and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def _shape_groups(keys, shape_for):
    groups = {}
    membership = []
    indices = {}
    for i, key in enumerate(keys):
        shape = shape_for(key)
        if shape not in indices:
            indices[shape] = len(indices)
            groups[shape] = []
        groups[shape].append(i)
        membership.append(indices[shape])
    return groups, tuple(membership)


_VERIFIED = object()


@dataclass(frozen=True, slots=True, init=False)
class _VerifiedIncrementalTotals:
    """Private evidence tied to one exact immutable audit and ordered keys.

    Only the verifier creates this receipt, after comparing actual ordered
    coefficient rows to a prior validated immutable compressed portfolio.
    It cannot be constructed by passing a caller-supplied set of totals.
    """
    previous: object = field(repr=False)
    source: object = field(repr=False)
    audit: object = field(repr=False)
    keys: tuple
    contract_totals: tuple
    pricing_keys: tuple
    pricing_totals: tuple
    membership: tuple[int, ...]
    rebuilt_contract_keys: frozenset
    rebuilt_pricing_keys: frozenset

    def __init__(self, *, previous, source, audit, keys, contract_totals, pricing_keys, pricing_totals,
                 membership, rebuilt_contract_keys, rebuilt_pricing_keys, seal):
        if seal is not _VERIFIED:
            raise ValueError("incremental coefficient evidence requires audited rows")
        for name, value in (("previous", previous), ("source", source), ("audit", audit), ("keys", keys), ("contract_totals", contract_totals),
                            ("pricing_keys", pricing_keys), ("pricing_totals", pricing_totals),
                            ("membership", membership), ("rebuilt_contract_keys", rebuilt_contract_keys),
                            ("rebuilt_pricing_keys", rebuilt_pricing_keys)):
            object.__setattr__(self, name, value)


def verify_incremental_totals(previous, audit, keys, *, source, shape_for):
    """Reuse only groups whose actual ordered binary64 input rows are unchanged.

    A stable sort establishes the same per-bucket original trade/cashflow
    order as the cold compiler. Changed groups are summed from their complete
    new rows, never by subtracting/addding floating-point bucket totals.
    """
    keys = tuple(keys)
    old_keys = tuple(bucket.key for bucket in previous.buckets)
    if len(set(keys)) != len(keys):
        raise ValueError("incremental contractual keys must be unique")
    old_group = {key: i for i, key in enumerate(old_keys)}
    old_constants, old_slopes, old_bounds = _grouped_rows(previous.audit, len(old_keys))
    constants, slopes, bounds = _grouped_rows(audit, len(keys))
    totals, rebuilt = [], set()
    for i, key in enumerate(keys):
        lo, hi = bounds[i:i+2]
        prior = old_group.get(key)
        if prior is not None:
            old_lo, old_hi = old_bounds[prior:prior+2]
            if (_same_rows(constants[lo:hi], old_constants[old_lo:old_hi])
                    and _same_rows(slopes[lo:hi], old_slopes[old_lo:old_hi])):
                bucket = previous.buckets[prior]
                totals.append((bucket.constant, bucket.rate_slope, bucket.contribution_count))
                continue
        totals.append((fsum(constants[lo:hi]), fsum(slopes[lo:hi]), int(hi-lo)))
        rebuilt.add(key)
    old_shapes, _ = _shape_groups(old_keys, shape_for)
    prior_pricing = {bucket.key: bucket for bucket in previous.pricing_buckets}
    shapes, membership = _shape_groups(keys, shape_for)
    pricing_totals, rebuilt_pricing = [], set()
    for shape, indices in shapes.items():
        current = tuple(keys[i] for i in indices)
        old = old_shapes.get(shape, ())
        if (shape in prior_pricing and current == tuple(old_keys[i] for i in old)
                and not rebuilt.intersection(current)):
            bucket = prior_pricing[shape]
            pricing_totals.append((bucket.constant, bucket.rate_slope, bucket.contract_bucket_count))
        else:
            pricing_totals.append((fsum(totals[i][0] for i in indices),
                                   fsum(totals[i][1] for i in indices), len(indices)))
            rebuilt_pricing.add(shape)
    return _VerifiedIncrementalTotals(
        previous=previous, source=source, audit=audit, keys=keys, contract_totals=tuple(totals),
        pricing_keys=tuple(shapes), pricing_totals=tuple(pricing_totals),
        membership=membership, rebuilt_contract_keys=frozenset(rebuilt),
        rebuilt_pricing_keys=frozenset(rebuilt_pricing), seal=_VERIFIED)
