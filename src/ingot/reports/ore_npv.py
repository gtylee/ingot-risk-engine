"""Typed ORE NPV rows and the shared CSV report writer."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite
from typing import Iterable

from ingot.reports.ore_csv_schema import NPV_COLUMNS, NA, _csv


class OreNpvNumberFormat(Enum):
    SOURCE_FIXED = "source_fixed"
    CORE_SIGNIFICANT = "core_significant"


@dataclass(frozen=True, slots=True)
class OreNpvReportRow:
    """One configured local/base trade valuation for the ORE NPV report."""

    trade_id: str
    trade_type: str
    maturity: date
    maturity_time: float
    npv_local: float
    npv_currency: str
    npv_base: float | None
    base_currency: str
    notional: float
    notional_currency: str
    notional_base: float | None
    netting_set: str
    counterparty: str

    def __post_init__(self) -> None:
        if (not self.trade_id or not self.trade_type or not self.npv_currency
                or not self.base_currency or not self.notional_currency):
            raise ValueError("ORE NPV row identity and currencies must be explicit")
        if isinstance(self.maturity, datetime) or not isinstance(self.maturity, date):
            raise ValueError("ORE NPV maturity must be a calendar date")
        numbers = (self.maturity_time, self.npv_local, self.npv_base,
                   self.notional, self.notional_base)
        if any(value is not None and not isfinite(float(value)) for value in numbers):
            raise ValueError("ORE NPV values must be finite")


def _number(value: float | None, places: int | None, na_string: str) -> str:
    if value is None:
        return na_string
    if places is None:
        return format(float(value), ".15g")
    return format(float(value), f".{places}f")


def render_ore_npv_report(
    rows: Iterable[OreNpvReportRow],
    *,
    number_format: OreNpvNumberFormat,
    delimiter: str = ",",
    na_string: str = NA,
) -> str:
    """Render typed local/base valuations using the ORE NPV column order."""
    if not isinstance(number_format, OreNpvNumberFormat):
        raise TypeError("an explicit supported ORE NPV number format is required")
    output: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, OreNpvReportRow):
            raise TypeError("ORE NPV reports require typed valued rows")
        fixed = number_format is OreNpvNumberFormat.SOURCE_FIXED
        output.append({
            "#TradeId": row.trade_id,
            "TradeType": row.trade_type,
            "Maturity": row.maturity.isoformat(),
            "MaturityTime": _number(row.maturity_time, 6, na_string),
            "NPV": _number(row.npv_local, 6 if fixed else None, na_string),
            "NpvCurrency": row.npv_currency,
            "NPV(Base)": _number(row.npv_base, 6 if fixed else None, na_string),
            "BaseCurrency": row.base_currency,
            "Notional": _number(row.notional, 2 if fixed else None, na_string),
            "NotionalCurrency": row.notional_currency,
            "Notional(Base)": _number(row.notional_base, 2 if fixed else None, na_string),
            "NettingSet": row.netting_set,
            "CounterParty": row.counterparty,
        })
    return _csv(NPV_COLUMNS, output, delimiter=delimiter)
