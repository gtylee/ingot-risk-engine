"""Ledger binding for known cash settlements of recorded Bermudan exercises."""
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


def _recorded_bermudan_closeout_inputs(run, *, netting_set, physical):
    if not isinstance(run, ObservationExerciseExposure):
        raise TypeError("source observation exercise result is required")
    if netting_set not in run.complete_netting_sets:
        raise ValueError("a fully represented source netting set is required")
    run.source.assembly.assert_sources_unchanged()
    run.csa_source.assert_unchanged()
    ids = tuple(tid for tid, name in zip(run.assignments.trade_ids, run.assignments.netting_sets, strict=True)
                if name == netting_set)
    payments = run.recorded_physical_payments if physical else run.recorded_cash_payments
    if not ids or any(tid not in payments for tid in ids):
        settlement = "physically settled" if physical else "cash-settled"
        raise ValueError(f"closeout is limited to nets of recorded {settlement} Bermudans")
    identity = run.numeraires.identity
    if identity.clock_reference_date != run.dates[0]:
        raise ValueError("source closeout requires an as-of scenario anchor")
    marks = _mark_cube(ids, run.dates, run.marks, identity)
    asof = run.dates[0]
    rows = tuple(
        (day, json.dumps((tid, kind), separators=(",", ":")),
         amount if physical else (amount,) * len(identity.path_ids))
        for tid in ids for kind, day, amount in payments[tid]
        if day > asof and (any(amount) if physical else amount != 0.)
    )
    digest = _source_digest(tuple(sorted(run.source_sha256.items())), netting_set, rows,
                            _path_output_digest(run.dates, identity, {tid: run.marks[tid] for tid in ids}))
    ledger = _ledger(netting_set, marks, rows, digest)
    return ExposureProductCloseoutInputs(
        netting_set, marks, NettingAssignments(ids, (netting_set,) * len(ids)), ledger, digest,
    )
