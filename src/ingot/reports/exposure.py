"""ORE-format trade and netting-set exposure row contracts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping, Sequence

from ingot.reports.schema import csv_report, currency, day, format_number, name, number


TRADE_FIELDS = ("EPE", "ENE", "AllocatedEPE", "AllocatedENE", "PFE", "BaselEE", "BaselEEE",
                "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")
NET_FIELDS = ("EPE", "ENE", "PFE", "ExpectedCollateral", "BaselEE", "BaselEEE",
              "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")


@dataclass(frozen=True, slots=True)
class ExposureRow:
    key: str
    date: date
    time: float
    currency: str
    values: Mapping[str, float]


def _render(asof: date, maturity: date, reporting_currency: str, rows: Sequence[ExposureRow],
            fields: tuple[str, ...], key_column: str) -> str:
    day(asof)
    if day(maturity) < asof:
        raise ValueError("maturity precedes asof")
    reporting_currency = currency(reporting_currency)
    if not rows:
        raise ValueError("exposure report needs computed rows")
    output: list[tuple[str, ...]] = []
    grouped: dict[str, list[ExposureRow]] = {}
    for row in rows:
        if not isinstance(row, ExposureRow) or currency(row.currency) != reporting_currency:
            raise ValueError("exposure row currency does not match report currency")
        key = name(row.key, key_column)
        if day(row.date) < asof or row.date > maturity or set(row.values) != set(fields):
            raise ValueError("exposure date or metric set is outside schema")
        time = number(row.time, "exposure time", nonnegative=True)
        if (row.date == asof) != (time == 0.0):
            raise ValueError("t0 must have asof date and zero time")
        grouped.setdefault(key, []).append(row)
        values = []
        for field in fields:
            value = number(row.values[field], field, nonnegative=field != "ExpectedCollateral")
            precision = 2 if key_column == "NettingSet" or field.startswith("TimeWeighted") else None
            values.append(format_number(value, precision))
        output.append((key, row.date.isoformat(), format_number(time, 6), *values))
    for key, group in grouped.items():
        if group[0].date != asof or any(b.date <= a.date or b.time <= a.time for a, b in zip(group, group[1:])):
            raise ValueError(f"{key} needs one t0 row followed by increasing dates and times")
    return csv_report((key_column, "Date", "Time", *fields), output)


def render_trade_exposure(asof: date, maturity: date, currency_code: str,
                          rows: Sequence[ExposureRow]) -> str:
    return _render(asof, maturity, currency_code, rows, TRADE_FIELDS, "TradeId")


def render_netting_exposure(asof: date, maturity: date, currency_code: str,
                            rows: Sequence[ExposureRow]) -> str:
    return _render(asof, maturity, currency_code, rows, NET_FIELDS, "NettingSet")
