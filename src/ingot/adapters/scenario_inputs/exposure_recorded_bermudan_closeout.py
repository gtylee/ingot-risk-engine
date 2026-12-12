"""Ledger binding for recorded Bermudan exercise settlement closeout."""
from __future__ import annotations

import json

from ingot.adapters.scenario_inputs.exposure_observation_exercise import (
    ObservationExerciseExposure,
)
from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    ExposureProductCloseoutInputs,
    _ledger,
    _mark_cube,
    _path_output_digest,
    _source_digest,
)
from ingot.exposure import NettingAssignments


def recorded_cash_bermudan_closeout_inputs(
    run: ObservationExerciseExposure, *, netting_set: str,
) -> ExposureProductCloseoutInputs:
    """Bind exact ex-payment marks and signed fixed settlements for one net.

    This bridge is deliberately cash-only: it cannot drop a live physical
    coupon or another trade's payment from a mixed net. An explicit CSA,
    default schedule and closeout schedule are selected by the caller.
    """
    return _recorded_bermudan_closeout_inputs(run, netting_set=netting_set, physical=False)


def recorded_mixed_bermudan_closeout_inputs(
    run: ObservationExerciseExposure, *, netting_set: str,
) -> ExposureProductCloseoutInputs:
    """Bind complete nets of recorded cash and physical Bermudan settlements."""
    return _recorded_bermudan_closeout_inputs(run, netting_set=netting_set, physical=None)


def _recorded_bermudan_closeout_inputs(run, *, netting_set, physical):
    if not isinstance(run, ObservationExerciseExposure):
        raise TypeError("source observation exercise result is required")
    if netting_set not in run.complete_netting_sets:
        raise ValueError("a fully represented source netting set is required")
    run.source.assembly.assert_sources_unchanged()
    run.csa_source.assert_unchanged()
    ids = tuple(tid for tid, name in zip(run.assignments.trade_ids, run.assignments.netting_sets, strict=True)
                if name == netting_set)
    cash, delivered = run.recorded_cash_payments, run.recorded_physical_payments
    if physical is True:
        sources = {tid: (True, delivered[tid]) for tid in ids if tid in delivered}
        settlement = "physically settled"
    elif physical is False:
        sources = {tid: (False, cash[tid]) for tid in ids if tid in cash}
        settlement = "cash-settled"
    else:
        sources = {}
        for tid in ids:
            in_cash, in_delivered = tid in cash, tid in delivered
            if in_cash == in_delivered:
                raise ValueError(
                    "mixed recorded closeout requires each complete-net trade to be exactly one "
                    "recorded cash or physical Bermudan")
            sources[tid] = (in_delivered, delivered[tid] if in_delivered else cash[tid])
        settlement = "mixed cash/physical"
    if not ids or len(sources) != len(ids):
        raise ValueError(f"closeout is limited to complete nets of recorded {settlement} Bermudans")
    identity = run.numeraires.identity
    if identity.clock_reference_date != run.dates[0]:
        raise ValueError("source closeout requires an as-of scenario anchor")
    marks = _mark_cube(ids, run.dates, run.marks, identity)
    asof = run.dates[0]
    rows = []
    for tid in ids:
        is_physical, entries = sources[tid]
        for kind, day, amount in entries:
            values = tuple(amount) if is_physical else (float(amount),) * len(identity.path_ids)
            if day > asof and any(value != 0. for value in values):
                rows.append((day, json.dumps((tid, kind), separators=(",", ":")), values))
    rows = tuple(rows)
    digest = _source_digest(tuple(sorted(run.source_sha256.items())), netting_set, rows,
                            _path_output_digest(run.dates, identity, {tid: run.marks[tid] for tid in ids}))
    ledger = _ledger(netting_set, marks, rows, digest)
    return ExposureProductCloseoutInputs(
        netting_set, marks, NettingAssignments(ids, (netting_set,) * len(ids)), ledger, digest,
    )
