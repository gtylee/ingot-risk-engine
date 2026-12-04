from datetime import date

import pytest

from ingot.reports.curves import CurveRow, render_curves
from ingot.reports.exposure import ExposureRow, NET_FIELDS, TRADE_FIELDS, render_netting_exposure, render_trade_exposure
from ingot.reports.xva import TRADE_ABSENT, XVA_FIELDS, XvaRow, render_xva


ASOF = date(2026, 1, 5)
MATURITY = date(2027, 1, 5)


def test_curve_header_order_and_discount_units() -> None:
    text = render_curves(ASOF, ("EUR", "EUR-EURIBOR-6M"),
                         (CurveRow("1Y", MATURITY, {"EUR": 0.95, "EUR-EURIBOR-6M": 0.96}),))
    assert text == "#Tenor,Date,EUR,EUR-EURIBOR-6M\n1Y,2027-01-05,0.95,0.96\n"
    with pytest.raises(ValueError, match="exactly"):
        render_curves(ASOF, ("EUR",), (CurveRow("1Y", MATURITY, {"USD": 0.95}),))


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
