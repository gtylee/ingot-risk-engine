from datetime import date
from dataclasses import replace
import csv
from io import StringIO

import pytest
import QuantLib as ql

from ingot.market_types import BuiltMarket
from ingot.reports.ore_curves_request import (CurvesRequest, UnsupportedCurvesReport,
                                              render_requested_curves)


ASOF = date(2016, 2, 5)
SOURCE = """<TodaysMarket>
  <Configuration id="default">
    <DiscountingCurvesId>eur_discount</DiscountingCurvesId>
    <IndexForwardingCurvesId>eur_forward</IndexForwardingCurvesId>
  </Configuration>
  <DiscountingCurves id="eur_discount">
    <DiscountingCurve currency="EUR">Yield/EUR/EUR1D</DiscountingCurve>
  </DiscountingCurves>
  <IndexForwardingCurves id="eur_forward">
    <Index name="EUR-EURIBOR-6M">Yield/EUR/EUR6M</Index>
  </IndexForwardingCurves>
</TodaysMarket>"""


def market():
    asof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    discount = ql.FlatForward(asof, .02, ql.Actual365Fixed())
    forward = ql.FlatForward(asof, .025, ql.Actual365Fixed())
    discount.enableExtrapolation()
    forward.enableExtrapolation()
    return BuiltMarket(ASOF, "EUR", {"EUR": discount},
                       {"EUR-EURIBOR-6M": forward}, {}, {},
                       {"discount:EUR": {"curve_id": "EUR1D"},
                        "forward:EUR-EURIBOR-6M": {"curve_id": "EUR6M"}})


def test_target_grid_order_dates_tenors_and_fixed_precision():
    request = CurvesRequest.from_parameters({"active": "Y", "configuration": "default",
                                             "grid": "240,1M",
                                             "outputTodaysMarketCalibration": "N"})
    assert not request.output_todays_market_calibration
    text = render_requested_curves(ASOF, request, SOURCE, market(), built_configuration="default")
    rows = list(csv.reader(StringIO(text)))
    assert rows[0] == ["#Tenor", "Date", "EUR", "EUR-EURIBOR-6M"]
    assert len(rows) == 241
    assert rows[1][:2] == ["1M", "2016-03-07"]
    assert rows[12][0] == "1Y"
    assert rows[-1][0] == "20Y"
    assert len(rows[1][2].split(".")[1]) == 15
    assert float(rows[1][2]) == pytest.approx(market().discount_curves["EUR"].discount(
        ql.Date(7, 3, 2016)), abs=1e-15)


def test_rejects_missing_or_wrong_source_and_other_report_object_roles():
    request = CurvesRequest("default", "2,1M", output_todays_market_calibration=False)
    with pytest.raises(UnsupportedCurvesReport, match="built source"):
        render_requested_curves(ASOF, request, SOURCE,
                                replace(market(), provenance={"discount:EUR": {"curve_id": "WRONG"},
                                                              "forward:EUR-EURIBOR-6M": {"curve_id": "EUR6M"}}),
                                built_configuration="default")
    with pytest.raises(UnsupportedCurvesReport, match="selection differs"):
        render_requested_curves(ASOF, request, SOURCE, market(), built_configuration="xois_eur")
    with_credit = SOURCE.replace("</TodaysMarket>", """<DefaultCurves id="default">
      <DefaultCurve name="BANK">Default/EUR/BANK</DefaultCurve>
    </DefaultCurves></TodaysMarket>""")
    with pytest.raises(UnsupportedCurvesReport, match="requested credit object"):
        render_requested_curves(ASOF, request, with_credit, market(), built_configuration="default")


def test_rejects_undeclared_grid_and_report_parameters():
    with pytest.raises(UnsupportedCurvesReport, match="todays-market calibration"):
        render_requested_curves(ASOF, CurvesRequest("default", "2,1M"), SOURCE,
                                market(), built_configuration="default")
    with pytest.raises(UnsupportedCurvesReport, match="unrepresented curves parameter"):
        CurvesRequest.from_parameters({"active": "Y", "unknown": "Y"})
    with pytest.raises(UnsupportedCurvesReport, match="bounded uniform TARGET"):
        render_requested_curves(ASOF, CurvesRequest("default", "ALPHA",
                                                    output_todays_market_calibration=False), SOURCE,
                                market(), built_configuration="default")
