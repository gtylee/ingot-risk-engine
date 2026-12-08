"""Bind held-out physical exercise path marks to exposure and paid-flow contracts.

No additional pricing or simulation occurs here. Exposure uses local domestic
LGM marks; CVA/DVA applies the recorded numeraire once. The paid ledger can be
passed to the common closeout adapter, with a caller-resolved CSA and gap
accumulation policy. This is not a native ORE entrypoint/report parity claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from ingot.adapters.scenario_inputs.exposure_product_closeout import (
    ExposureProductCloseoutInputs, _ledger, _mark_cube, _path_output_digest, _source_digest,
)
from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, ExposureProfiles, NettingAssignments,
    NumerairePaths, XvaResult, aggregate_exposures, aggregate_raw_exposures,
    compute_cva_dva, deflate_marks, numeraire_paths_from_date_path,
)
from ingot.scenario_pricing.lgm_exercise_path_types import LgmExercisePathValues


@dataclass(frozen=True, slots=True)
class ExerciseExposureResult:
    """Exposure and unilateral credit losses on an aligned held-out path run."""

    closeout_inputs: Mapping[str, ExposureProductCloseoutInputs]
    numeraire_paths: NumerairePaths
    raw_exposure: Mapping[str, ExposureProfiles]
    deflated_exposure: Mapping[str, DeflatedExposureProfiles]
    xva: Mapping[str, XvaResult]


def exercise_exposure_xva(
    values: Sequence[LgmExercisePathValues],
    assignments: NettingAssignments,
    credits: Mapping[str, CreditInputs],
    *, quantile: float = 0.95,
) -> ExerciseExposureResult:
    """Aggregate exercise-aware marks and signed coupon/fee rows by netting set.

    All products must have been valued out of sample, using the same held-out
    paths and domestic LGM numeraire. Callers provide exact netting-set IDs and
    credit curves on that unchanged date grid; no source mapping is guessed.
    """
    rows = tuple(values)
    if not rows or any(not isinstance(value, LgmExercisePathValues) for value in rows):
        raise TypeError("typed physical exercise path results are required")
    if not isinstance(assignments, NettingAssignments):
        raise TypeError("explicit exercise netting assignments are required")
    ids = tuple(value.trade_id for value in rows)
    if ids != assignments.trade_ids:
        raise ValueError("exercise trade and assignment axes must match in order")
    first = rows[0]
    identity, dates = first.identity, first.dates
    if any(not value.independent_policy for value in rows):
        raise ValueError("exercise exposure requires a held-out stochastic policy, not in-sample diagnostics")
    if any(value.identity != identity or value.dates != dates
           or value.path_arrays_fingerprint != first.path_arrays_fingerprint
           or value.model_spec_fingerprint != first.model_spec_fingerprint
           or value.model_fingerprints != first.model_fingerprints
           or value.discount_curve_fingerprint != first.discount_curve_fingerprint
           or not np.array_equal(value.numeraire_values, first.numeraire_values)
           for value in rows):
        raise ValueError("exercise path marks must share evaluation paths, model, grid, and numeraire")
    if set(credits) != set(assignments.netting_sets):
        raise ValueError("each assigned netting set requires exactly one explicit credit input")
    for credit in credits.values():
        if (not isinstance(credit, CreditInputs) or credit.dates != dates
                or credit.clock_id != identity.day_counter
                or credit.counterparty_survival[0] != 1 or credit.own_survival[0] != 1):
            raise ValueError("exercise credit must match the path clock/grid and begin at survival one")

    marks = _mark_cube(ids, dates, {value.trade_id: value.raw_marks for value in rows}, identity)
    numeraire = numeraire_paths_from_date_path(dates, first.numeraire_values,
                                            clock_id=identity.day_counter, identity=identity)
    raw_exposure = aggregate_raw_exposures(marks, assignments, quantile=quantile)
    discounted = deflate_marks(marks, numeraire)
    deflated_exposure = aggregate_exposures(discounted, assignments, quantile=quantile)
    closeouts = {}
    netting_by_id = dict(zip(ids, assignments.netting_sets))
    for netting_set in dict.fromkeys(assignments.netting_sets):
        payments = []
        lineage = []
        named_arrays = {}
        for value in rows:
            if netting_by_id[value.trade_id] != netting_set:
                continue
            lineage.append((value.trade_id, value.projection_index, value.projection_curve_reference,
                            value.projection_curve_fingerprint, value.policy_training_identity,
                            value.policy_training_path_fingerprint, value.exercise_dates,
                            value.notice_dates, value.fee_payment_dates, value.exercise_event_by_path))
            named_arrays[json.dumps((value.trade_id, "marks"))] = value.raw_marks
            for kind, amounts in (("exercise-fee", value.paid_fee_cashflows),
                                  ("exercise-coupon", value.paid_coupon_cashflows)):
                named_arrays[json.dumps((value.trade_id, kind))] = amounts
                for day, amount in zip(dates, amounts):
                    if np.any(amount != 0):
                        payment_id = json.dumps((value.trade_id, kind, day.isoformat()),
                                                separators=(",", ":"))
                        payments.append((day, payment_id, amount))
        digest = _source_digest(netting_set, first.path_arrays_fingerprint,
                                first.model_spec_fingerprint, first.discount_curve_fingerprint,
                                tuple(lineage), _path_output_digest(dates, identity, named_arrays))
        closeouts[netting_set] = ExposureProductCloseoutInputs(
            netting_set, marks, assignments, _ledger(netting_set, marks, payments, digest), digest,
        )
    return ExerciseExposureResult(
        MappingProxyType(closeouts), numeraire, MappingProxyType(raw_exposure),
        MappingProxyType(deflated_exposure),
        MappingProxyType({netting: compute_cva_dva(profile, credits[netting])
                          for netting, profile in deflated_exposure.items()}),
    )
