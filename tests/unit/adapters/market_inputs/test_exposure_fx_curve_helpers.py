from datetime import date
from types import SimpleNamespace

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
    build_selected_fx_forward_curve, selected_fx_forward_known_currencies,
    selected_native_discount_references,
)
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from xml.etree import ElementTree as ET


def test_selected_fx_forward_build_uses_inccy_curve_and_reprices_on_quotes(tmp_path):
    config = tmp_path / "curveconfig.xml"
    conventions = tmp_path / "conventions.xml"
    market = tmp_path / "market.txt"
    config.write_text("""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>EUR-IN-USD</CurveId><Currency>EUR</Currency><Segments>
        <CrossCurrency><Type>FX Forward</Type><Quotes>
          <Quote>FXFWD/RATE/EUR/USD/ON</Quote>
          <Quote>FXFWD/RATE/EUR/USD/TN</Quote>
          <Quote>FXFWD/RATE/EUR/USD/1W</Quote>
          <Quote>FXFWD/RATE/EUR/USD/1Y</Quote>
        </Quotes><Conventions>EURUSD</Conventions><DiscountCurve/>
        <SpotRate>FX/RATE/EUR/USD</SpotRate></CrossCurrency>
      </Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
      <InterpolationMethod>LogLinear</InterpolationMethod>
      <InterpolationVariable>Discount</InterpolationVariable><Extrapolation>true</Extrapolation>
    </YieldCurve></YieldCurves></CurveConfiguration>""", encoding="utf-8")
    conventions.write_text("""<Conventions><FX><Id>EURUSD</Id>
      <SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
      <SpotDays>2</SpotDays><AdvanceCalendar>TARGET,US</AdvanceCalendar>
      <Convention>F</Convention><PointsFactor>10000</PointsFactor>
      <SpotRelative>true</SpotRelative></FX></Conventions>""", encoding="utf-8")
    market.write_text("""20250210 FX/RATE/EUR/USD 1.03181717
20250210 FXFWD/RATE/EUR/USD/ON -0.00003
20250210 FXFWD/RATE/EUR/USD/TN -0.00004
20250210 FXFWD/RATE/EUR/USD/1W -0.00020
20250210 FXFWD/RATE/EUR/USD/1Y -0.00200
""", encoding="utf-8")

    reference_date = ql.Date(10, 2, 2025)
    ql.Settings.instance().evaluationDate = reference_date
    native_known_curve = ql.FlatForward(reference_date, 0.04, ql.Actual365Fixed())
    spot = CcsFxSpot("FX/EUR/USD", "EURUSD", "FX/RATE/EUR/USD", 1.03181717)
    result = build_selected_fx_forward_curve(
        reference="Yield/EUR/EUR-IN-USD", asof=date(2025, 2, 10),
        curve_config_file=config, conventions_file=conventions, market_file=market,
        available_curves={"Yield/USD/USD-SOFR": native_known_curve},
        selected_spots={"FX/EUR/USD": spot},
        native_discount_references={"USD": "Yield/USD/USD-SOFR"},
    )

    assert {pillar.quote_key for pillar in result.pillars} == {
        "FXFWD/RATE/EUR/USD/ON", "FXFWD/RATE/EUR/USD/TN",
        "FXFWD/RATE/EUR/USD/1W", "FXFWD/RATE/EUR/USD/1Y",
    }
    assert max(abs(pillar.residual) for pillar in result.pillars) < 1e-8


def test_fx_forward_known_currency_is_derived_from_selected_curve_quote_pair():
    config = ET.fromstring("""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>EUR-IN-USD</CurveId><Currency>EUR</Currency><Segments>
        <CrossCurrency><Type>FX Forward</Type><Quotes>
          <Quote>FXFWD/RATE/EUR/USD/ON</Quote>
        </Quotes></CrossCurrency></Segments></YieldCurve></YieldCurves></CurveConfiguration>""")

    assert selected_fx_forward_known_currencies(config, {"Yield/EUR/EUR-IN-USD"}) == {"USD"}

def test_native_discount_selection_reports_missing_role_or_currency():
    with pytest.raises(ExposureMarketAssemblyError, match="no pricing market role"):
        selected_native_discount_references({}, currencies={"CHF"})
    role = SimpleNamespace(objects={
        "DiscountingCurves": SimpleNamespace(values={"GBP": "Yield/GBP/GBP-SONIA"}),
    })
    with pytest.raises(ExposureMarketAssemblyError, match="lacks discount curve for CHF"):
        selected_native_discount_references({"inccy": role}, currencies={"CHF"})
