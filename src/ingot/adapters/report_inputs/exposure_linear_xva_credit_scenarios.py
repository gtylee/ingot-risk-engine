"""Apply source-validated scenario credit survival to linear XVA inputs."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.errors import UnsupportedInputError


def apply_xva_credit_survival_overrides(
    survival: Mapping[str, tuple[float, ...]], dates,
    *, curve_overrides: Mapping[str, object] | None = None,
    survival_overrides: Mapping[str, tuple[float, ...]] | None = None,
) -> dict[str, tuple[float, ...]]:
    """Apply dated QL curves or date-aligned survival vectors by source ref."""
    result = dict(survival)
    for reference, curve in (curve_overrides or {}).items():
        if reference not in result:
            raise UnsupportedInputError("XVA credit override is outside selected source obligors")
        values = []
        for day in dates:
            try:
                value = float(curve.survivalProbability(ql.Date.from_date(day), True))
            except (AttributeError, RuntimeError, TypeError) as exc:
                raise UnsupportedInputError("XVA credit override is not a dated survival curve") from exc
            if not np.isfinite(value) or not 0.0 < value <= 1.0:
                raise UnsupportedInputError("XVA credit override has invalid survival probability")
            values.append(value)
        result[reference] = tuple(values)
    for reference, values in (survival_overrides or {}).items():
        vector = tuple(float(value) for value in values)
        if (reference not in result or len(vector) != len(dates)
                or any(not np.isfinite(value) or not 0.0 < value <= 1.0 for value in vector)
                or any(right > left for left, right in zip(vector, vector[1:]))):
            raise UnsupportedInputError("XVA survival override differs from selected source dates")
        result[reference] = vector
    return result


__all__ = ["apply_xva_credit_survival_overrides"]
