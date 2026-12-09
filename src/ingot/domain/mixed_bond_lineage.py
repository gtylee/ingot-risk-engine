"""Validate mixed-book receipts against their actual selected raw mark lineage."""
from __future__ import annotations

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.exposure.native import (
    netting_assignments, validate_credit_coverage, xva_for_assignments,
)


def validate_mixed_exposure_receipt(*, paths, exposure, xva, assignments, credit):
    """Bind actual CP/net assignments, once-deflated marks and static credit.

    The arrays are immutable; comparisons consequently need no defensive
    copy. Deflation verification uses bounded path blocks rather than
    materializing a duplicate portfolio cube.
    """
    if bool(assignments) != (exposure is not None) or (exposure is None) != (xva is None):
        raise ValueError("each reported XVA must have its own matching exposure and assignments")
    validate_credit_coverage(credit=credit, assignments=assignments,
                             asof=paths.grid.calendar_dates[0])
    if exposure is None:
        return
    if (exposure.raw_cube.identity != paths.identity
            or exposure.raw_cube.dates != paths.grid.calendar_dates
            or set(exposure.profiles) != set(xva.by_netting_set)
            or netting_assignments(assignments) != exposure.assignments):
        raise ValueError("mixed exposure and XVA must bind actual ordered mark assignments and shared scenario")
    raw_marks = exposure.raw_cube.marks
    deflated_marks = exposure.deflated_cube.values
    if not isinstance(raw_marks, Float64Array) or not isinstance(deflated_marks, Float64Array):
        raise ValueError("native mixed exposure requires immutable float64 raw and deflated marks")
    raw, deflated = raw_marks.array, deflated_marks.array
    numeraire = paths.numeraires[paths.measure_currency].T
    # One date-path row at a time, bounded even for large path counts.
    ndates = raw.shape[2]
    block = max(1, (32 * 1024**2) // (9 * ndates))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for trade in range(raw.shape[0]):
            for start in range(0, raw.shape[1], block):
                subset = slice(start, start + block)
                if not np.array_equal(raw[trade, subset] / numeraire[subset],
                                      deflated[trade, subset]):
                    raise ValueError("mixed exposure marks must be deflated exactly once by the shared numeraire")
    if xva_for_assignments(credit=credit, exposure=exposure, assignments=assignments) != xva:
        raise ValueError("mixed XVA does not match its recorded static credit configuration")


def validate_combined_marks(*, combined_cube, retained_cubes, label):
    """Verify every combined row against its independently retained raw source."""
    expected = {}
    for cube, selected in retained_cubes:
        if cube is not None:
            for key, mark in zip(cube.trade_ids, cube.marks.array, strict=True):
                if selected is None or key in selected:
                    if key in expected:
                        raise ValueError(f"{label} repeats a retained mark identity")
                    expected[key] = mark
    if set(expected) != set(combined_cube.trade_ids):
        raise ValueError(f"{label} marks must match the explicitly combined assignments")
    for key, mark in zip(combined_cube.trade_ids, combined_cube.marks.array, strict=True):
        if not np.array_equal(mark, expected[key]):
            raise ValueError(f"{label} raw mark differs from its retained source mark")


def signed_sleeve_marks(*, bond_cube, trade_ids):
    """Sum the explicitly ordered holding rows without any positive-part clipping."""
    positions = {key: i for i, key in enumerate(bond_cube.trade_ids)}
    values = np.zeros(bond_cube.marks.shape[1:])
    for key in trade_ids:
        values += bond_cube.marks.array[positions[key]]
    return values
