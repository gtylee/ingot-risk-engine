"""Named monthly inflation indices and scoped QuantLib fixing state.

The built-in names follow OREData's parseZeroInflationIndex registry where
QuantLib-Python exposes the same monthly index. Custom index conventions and
non-monthly frequencies require separate typed convention support.
"""
from __future__ import annotations

from calendar import monthrange
from contextlib import contextmanager
from datetime import date
from typing import Iterator

import QuantLib as ql

from ingot.errors import UnsupportedInputError


# Named conventions, not currency assumptions. ORE also supports custom
# ZeroInflationIndex definitions and additional QuantExt types; fail closed.
_MONTHLY_INDEX_FACTORIES = {
    "EUHICP": ql.EUHICP, "EUHICPXT": ql.EUHICPXT,
    "FRHICP": ql.FRHICP, "UKRPI": ql.UKRPI,
    "USCPI": ql.USCPI, "ZACPI": ql.ZACPI,
}


def inflation_index(name: str, handle: ql.ZeroInflationTermStructureHandle | None = None):
    try:
        constructor = _MONTHLY_INDEX_FACTORIES[name]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported named monthly inflation index {name!r}") from exc
    result = constructor(handle if handle is not None else ql.ZeroInflationTermStructureHandle())
    if result.frequency() != ql.Monthly:
        raise UnsupportedInputError(f"inflation index {name!r} is not monthly")
    return result


def month_start(day: date) -> date:
    return day.replace(day=1)


def inflation_interpolation(value: str) -> int:
    # QuantLib's non-interpolated named indices use Flat for AsIndex.
    try:
        return {"AsIndex": ql.CPI.Flat, "Flat": ql.CPI.Flat, "Linear": ql.CPI.Linear}[value]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported inflation interpolation {value!r}") from exc


def _monthly_history(index) -> tuple:
    """Retain existing QL monthly history exactly, rejecting unusual partial histories."""
    ts = index.timeSeries()
    old, count = {}, {}
    for day, value in zip(ts.dates(), ts.values()):
        month = ql.inflationPeriod(day, ql.Monthly)[0]
        if month in old and old[month] != value:
            raise UnsupportedInputError("inconsistent pre-existing monthly QL inflation history")
        old[month] = value
        count[month] = count.get(month, 0) + 1
    if any(count[month] != monthrange(month.year(), month.month())[1] for month in old):
        raise UnsupportedInputError("partial pre-existing monthly QL inflation history")
    return tuple(old.items())


@contextmanager
def inflation_fixing_scope(
    asof: date, name: str, history: tuple[tuple[date, float], ...],
) -> Iterator[ql.ZeroInflationIndex]:
    """Use only caller-supplied historical CPI, restoring the prior process state.

    QuantLib inflation fixings are stored for the whole observation month.
    As with other QuantLib stateful builders, concurrent jobs should use
    separate processes, not shared threads.
    """
    index = inflation_index(name)
    old_history = _monthly_history(index)
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date.from_date(asof)
        index.clearFixings()
        for day, value in history:
            index.addFixing(ql.Date.from_date(day), value)
        yield index
    finally:
        try:
            index.clearFixings()
            for day, value in old_history:
                index.addFixing(day, value)
        finally:
            settings.evaluationDate = old_date
