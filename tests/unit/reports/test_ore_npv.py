from __future__ import annotations

import csv
from datetime import date
from io import StringIO

import pytest

from ingot.reports.ore_csv_schema import NPV_COLUMNS
from ingot.reports.ore_npv import (
    OreNpvNumberFormat, OreNpvReportRow, render_ore_npv_report,
)


def _row(**updates) -> OreNpvReportRow:
    values = {
        "trade_id": "trade-1",
        "trade_type": "Swap",
        "maturity": date(2030, 1, 2),
        "maturity_time": 4.126027397260274,
        "npv_local": 125.5,
        "npv_currency": "EUR",
        "npv_base": 137.8,
        "base_currency": "USD",
        "notional": 1000.0,
        "notional_currency": "EUR",
        "notional_base": 1098.0,
        "netting_set": "ns-1",
        "counterparty": "cp-1",
    }
    values.update(updates)
    return OreNpvReportRow(**values)


def test_npv_report_preserves_configured_base_currency_and_source_precision():
    content = render_ore_npv_report([_row()], number_format=OreNpvNumberFormat.SOURCE_FIXED)
    reader = csv.DictReader(StringIO(content))
    assert tuple(reader.fieldnames or ()) == NPV_COLUMNS
    row = next(reader)
    assert row["BaseCurrency"] == "USD"
    assert row["NpvCurrency"] == "EUR"
    assert row["NPV(Base)"] == "137.800000"
    assert row["Notional(Base)"] == "1098.00"


def test_npv_report_keeps_unknown_base_values_as_na():
    row = _row(npv_base=None, notional_base=None)
    content = render_ore_npv_report([row], number_format=OreNpvNumberFormat.CORE_SIGNIFICANT)
    values = next(csv.DictReader(StringIO(content)))
    assert values["BaseCurrency"] == "USD"
    assert values["MaturityTime"] == "4.126027"
    assert values["NPV(Base)"] == "#N/A"
    assert values["Notional(Base)"] == "#N/A"


def test_npv_report_rejects_implicit_currency_and_nonfinite_values():
    with pytest.raises(ValueError, match="currencies must be explicit"):
        _row(base_currency="")
    with pytest.raises(ValueError, match="must be finite"):
        _row(npv_local=float("nan"))
