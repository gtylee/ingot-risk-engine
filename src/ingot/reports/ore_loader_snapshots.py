"""Native CSV wire contract for already resolved loader inventories."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.reports.schema import csv_report, day, format_number, name


MARKET_DATA_FILENAME = "marketdata.csv"
FIXINGS_FILENAME = "fixings.csv"
DIVIDENDS_FILENAME = "dividends.csv"


@dataclass(frozen=True, slots=True)
class LoaderDatum:
    date: date
    name: str
    value: float


@dataclass(frozen=True, slots=True)
class LoaderDividend:
    ex_date: date
    name: str
    amount: float
    payment_date: date


def _data_report(columns: tuple[str, ...], rows: tuple[LoaderDatum, ...]) -> str:
    return csv_report(columns, [(day(row.date).isoformat(), name(row.name, "loader datum"),
                                  format_number(row.value, 10)) for row in rows])


def render_market_data(rows: tuple[LoaderDatum, ...]) -> str:
    return _data_report(("datumDate", "datumId", "datumValue"), rows)


def render_fixings(rows: tuple[LoaderDatum, ...]) -> str:
    return _data_report(("fixingDate", "fixingId", "fixingValue"), rows)


def render_dividends(rows: tuple[LoaderDividend, ...]) -> str:
    return csv_report(("dividendExDate", "equityId", "dividendRate", "dividendPaymentDate"), [
        (day(row.ex_date).isoformat(), name(row.name, "loader equity"),
         format_number(row.amount, 10), day(row.payment_date).isoformat())
        for row in rows
    ])
