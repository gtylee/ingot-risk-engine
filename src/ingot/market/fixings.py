"""Focused ORE market compilation and evaluation helpers."""
from __future__ import annotations
from bisect import bisect_left
from calendar import monthrange
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from typing import Mapping, Sequence
import re
import xml.etree.ElementTree as ET
try:
    import QuantLib as ql
except ImportError as exc:
    raise ImportError("INGOT market compilation requires QuantLib-Python") from exc
from ingot.errors import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.conventions.indices import make_index
from ingot.conventions.indices import IndexOverrideSpec
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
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


def _read_fixings(request: RunRequest) -> dict[tuple[str, date], float]:
    if request.fixing_data_file is None or not request.fixing_data_file.exists():
        return {}
    result: dict[tuple[str, date], float] = {}
    for line_no, line in enumerate(request.fixing_data_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"invalid fixing record on line {line_no}")
        try:
            fixing_date = datetime.strptime(fields[0], "%Y%m%d").date()
            value = float(fields[2])
        except ValueError as exc:
            raise ValueError(f"invalid fixing record on line {line_no}: {line!r}") from exc
        key = (fields[1], fixing_date)
        if key in result:
            raise ValueError(f"duplicate fixing for {key[0]} on {key[1]}")
        if not (-float("inf") < value < float("inf")):
            raise ValueError(f"non-finite fixing on line {line_no}")
        result[key] = value
    return result
