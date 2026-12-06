"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from datetime import date
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import IndexOverrideSpec, make_index
from .ql_conventions import _date


def _project_asof_fixing(index_name: str, asof: date,
                         forwarding_curve: ql.YieldTermStructure, *,
                         override: IndexOverrideSpec | None = None) -> float:
    """Project an as-of fixing from an explicitly supported index and curve."""
    try:
        index = make_index(index_name, forwarding_curve=forwarding_curve,
                           override=override)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"cannot imply as-of fixing for unsupported index {index_name!r}: {exc}"
        ) from exc
    fixing_date = _date(asof)
    value_date = index.valueDate(fixing_date)
    maturity_date = index.maturityDate(value_date)
    accrual = index.dayCounter().yearFraction(value_date, maturity_date)
    if accrual <= 0:
        raise UnsupportedInputError(f"invalid index accrual for implied fixing {index_name} on {asof}")
    return (forwarding_curve.discount(value_date) /
            forwarding_curve.discount(maturity_date) - 1.0) / accrual
