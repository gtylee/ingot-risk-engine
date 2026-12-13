import csv
from datetime import date
from io import StringIO
from math import nextafter

import pytest
import QuantLib as ql

from ingot.reports.exposure import ExposureRow, NET_FIELDS, TRADE_FIELDS, render_netting_exposure, render_trade_exposure
from ingot.reports.xva import TRADE_ABSENT, XVA_FIELDS, XvaRow, render_xva


ASOF = date(2026, 1, 5)
MATURITY = date(2027, 1, 5)


def test_trade_and_net_exposure_signs_t0_and_currency() -> None:
    trade0 = {field: 0.0 for field in TRADE_FIELDS}
    trade1 = dict(trade0, EPE=12.0, ENE=4.0, PFE=20.0)
    rows = (ExposureRow("T1", ASOF, 0.0, "EUR", trade0),
            ExposureRow("T1", MATURITY, 1.0, "EUR", trade1))
    text = render_trade_exposure(ASOF, MATURITY, "EUR", rows)
    assert text.startswith("#TradeId,Date,Time,EPE,ENE,AllocatedEPE")
    assert "T1,2027-01-05,1.000000,12,4,0,0,20" in text
    net = {field: 0.0 for field in NET_FIELDS}
    net["ExpectedCollateral"] = -5.0
    net_rows = (ExposureRow("N1", ASOF, 0.0, "EUR", net),
                ExposureRow("N1", MATURITY, 1.0, "EUR", net))
    assert "0.00,0.00,0.00,-5.00" in render_netting_exposure(ASOF, MATURITY, "EUR", net_rows)
    with pytest.raises(ValueError, match="currency"):
        render_trade_exposure(ASOF, MATURITY, "USD", rows)
    with pytest.raises(ValueError, match="nonnegative"):
        render_trade_exposure(ASOF, MATURITY, "EUR", rows[:-1] +
                              (ExposureRow("T1", MATURITY, 1.0, "EUR", dict(trade1, ENE=-4.0)),))


@pytest.mark.parametrize("value,expected", (
    (-0.0, "0"), (0.125, "0"), (nextafter(.5, 0.), "0"), (.5, "1"),
    (nextafter(.5, 1.), "1"), (1.5, "2"), (nextafter(2.5, 2.), "2"),
    (2.5, "3"), (nextafter(2.5, 3.), "3"), (3.875, "4"),
    (1826694.5, "1826695"),
))
def test_ore_trade_pfe_uses_pinned_native_whole_number_rounding(value, expected):
    metrics = dict.fromkeys(TRADE_FIELDS, 0.0)
    metrics.update(PFE=value, EPE=2.5, AllocatedENE=-2.5)
    rows = (ExposureRow("T2", ASOF, 0.0, "EUR", metrics),
            ExposureRow("T1", ASOF, 0.0, "EUR", metrics))
    text = render_trade_exposure(ASOF, MATURITY, "EUR", rows)
    records = list(csv.DictReader(StringIO(text)))
    assert [row["#TradeId"] for row in records] == ["T2", "T1"]
    assert [row["PFE"] for row in records] == [expected] * 2
    assert expected == f"{ql.ClosestRounding(0)(value):.0f}"
    # Native trade exposure uses the same zero-decimal Closest formatter
    # for EPE and signed allocations; the PFE cases above are unchanged.
    assert records[0]["EPE"] == "3" and records[0]["AllocatedENE"] == "-3"
    assert metrics["PFE"] == value


def test_only_trade_pfe_rounding_changes_and_negative_pfe_stays_invalid():
    net = dict.fromkeys(NET_FIELDS, 0.0) | {"PFE": 2.5}
    text = render_netting_exposure(ASOF, MATURITY, "EUR", (ExposureRow("N1", ASOF, 0.0, "EUR", net),))
    assert next(csv.DictReader(StringIO(text)))["PFE"] == "2.50"
    negative = dict.fromkeys(TRADE_FIELDS, 0.0) | {"PFE": -.5}
    with pytest.raises(ValueError, match="PFE must be nonnegative"):
        render_trade_exposure(ASOF, MATURITY, "EUR", (ExposureRow("T1", ASOF, 0.0, "EUR", negative),))


def test_xva_net_and_trade_absence_signed_funding_and_exact_columns() -> None:
    net = {field: 1.0 for field in XVA_FIELDS}
    net["FCA"] = -2.5
    trade = {field: (None if field in TRADE_ABSENT else 0.5) for field in XVA_FIELDS}
    rows = (XvaRow(None, "N1", "EUR", "None", net),
            XvaRow("T1", "N1", "EUR", "None", trade))
    text = render_xva("EUR", rows)
    lines = text.splitlines()
    assert lines[0].startswith("#TradeId,NettingSetId,CVA,DVA,FBA,FCA")
    assert len(lines[0].split(",")) == len(lines[1].split(",")) == 22
    assert lines[1].startswith(",N1,1.00,1.00,1.00,-2.50")
    assert lines[2].startswith("T1,N1,0.50,0.50")
    assert lines[2].count("#N/A") == len(TRADE_ABSENT)
    with pytest.raises(ValueError, match="absence"):
        render_xva("EUR", (rows[0], XvaRow("T1", "N1", "EUR", "None", dict(trade, CVA=None))))


def test_xva_netting_row_marks_uncomputed_adjustments_unavailable():
    values = {field: None for field in XVA_FIELDS}
    values.update({"CVA": 2.5, "AllocatedCVA": 2.5,
                   "BaselEPE": 3.0, "BaselEEPE": 3.5})
    text = render_xva("EUR", (XvaRow(None, "N1", "EUR", "None", values),))
    row = text.splitlines()[1].split(",")
    assert row[2] == "2.50"
    assert row[5] == "#N/A"
    assert row.count("#N/A") == len(XVA_FIELDS) - 4
