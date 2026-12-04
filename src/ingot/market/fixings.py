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
from ingot.adapters.ore_input import UnsupportedInputError
from ingot.curve_views import ContinuousCurveView
from ingot.domain import (CashflowSpec, CompiledCashflow, EvaluatedFXForward,
                          CapFloorTrade, FXForward, RunRequest, Swap, SwapLeg,
                          ValuationContext)
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.scenario_identity import canonical_day_counter
from .conventions import _date, _overnight_index, _period


def _project_asof_fixing(index_name: str, asof: date,
                         forwarding_curve: ql.YieldTermStructure) -> float:
    """Project an as-of fixing from an explicitly supported index and curve."""
    handle = ql.YieldTermStructureHandle(forwarding_curve)
    key = index_name.upper()
    if key == "EUR-EURIBOR-3M":
        index = ql.Euribor3M(handle)
    elif key == "EUR-EURIBOR-6M":
        index = ql.Euribor6M(handle)
    elif key in {"USD-LIBOR-3M", "USD-LIBOR-6M"}:
        period = _period(key.rsplit("-", 1)[-1])
        index = ql.USDLibor(period, handle)
    elif key in {"GBP-LIBOR-3M", "GBP-LIBOR-6M"}:
        period = _period(key.rsplit("-", 1)[-1])
        index = ql.GBPLibor(period, handle)
    elif key in {"EUR-EONIA", "EUR-ESTER", "EUR-ESTR", "GBP-SONIA", "USD-SOFR", "USD-FEDFUNDS"}:
        index = _overnight_index(key)
    else:
        raise UnsupportedInputError(f"cannot imply as-of fixing for unsupported index {index_name!r}")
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
