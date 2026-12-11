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
from ingot.errors import UnsupportedInputError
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
    </YieldCurve>
    <YieldCurve><CurveId>USD-SOFR</CurveId><Currency>USD</Currency></YieldCurve>
    <YieldCurve><CurveId>EUR-LOCAL</CurveId><Currency>EUR</Currency></YieldCurve>
    </YieldCurves></CurveConfiguration>""", encoding="utf-8")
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
    assert result.curve.discount(reference_date + ql.Period("3M")) == pytest.approx(
        native_known_curve.discount(reference_date + ql.Period("3M")), abs=0.0001)

    # A curve object can fit the same forward points even with the wrong
    # collateral currency. Reject its role before creating the helper.
    wrong_curve = ql.FlatForward(reference_date, 0.01, ql.Actual365Fixed())
    for wrong_reference in ("Yield/EUR/EUR-LOCAL", "Yield/USD/EUR-LOCAL"):
        with pytest.raises(UnsupportedInputError, match="currency differs"):
            build_selected_fx_forward_curve(
                reference="Yield/EUR/EUR-IN-USD", asof=date(2025, 2, 10),
                curve_config_file=config, conventions_file=conventions, market_file=market,
                available_curves={wrong_reference: wrong_curve},
                selected_spots={"FX/EUR/USD": spot},
                native_discount_references={"USD": wrong_reference},
            )

    # The validated fallback must be economically identical to specifying
    # the correct discount curve directly in the FX-forward recipe.
    explicit_config = ET.parse(config)
    explicit_config.find("./YieldCurves/YieldCurve/Segments/CrossCurrency/DiscountCurve").text = "USD-SOFR"
    explicit_config.write(config)
    explicit = build_selected_fx_forward_curve(
        reference="Yield/EUR/EUR-IN-USD", asof=date(2025, 2, 10),
        curve_config_file=config, conventions_file=conventions, market_file=market,
        available_curves={"Yield/USD/USD-SOFR": native_known_curve},
        selected_spots={"FX/EUR/USD": spot}, native_discount_references={},
    )
    for months in (1, 3, 12):
        day = reference_date + ql.Period(months, ql.Months)
        assert result.curve.discount(day) == explicit.curve.discount(day)


@pytest.mark.parametrize("discount_curve,expected", [
    ("", {"USD"}),
    ("<DiscountCurve/>", {"USD"}),
    ("<DiscountCurve>  </DiscountCurve>", {"USD"}),
    ("<DiscountCurve>USD-SOFR</DiscountCurve>", set()),
])
def test_fx_forward_known_currency_is_derived_only_for_fallback(discount_curve, expected):
    config = ET.fromstring(f"""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>EUR-IN-USD</CurveId><Currency>EUR</Currency><Segments>
        <CrossCurrency><Type>FX Forward</Type><Quotes>
          <Quote>FXFWD/RATE/EUR/USD/ON</Quote>
        </Quotes>{discount_curve}</CrossCurrency></Segments></YieldCurve></YieldCurves></CurveConfiguration>""")

    assert selected_fx_forward_known_currencies(config, {"Yield/EUR/EUR-IN-USD"}) == expected

def test_native_discount_selection_reports_missing_role_or_currency():
    with pytest.raises(ExposureMarketAssemblyError, match="no pricing market role"):
        selected_native_discount_references({}, currencies={"CHF"}, config_root=ET.Element("CurveConfiguration"))
    role = SimpleNamespace(objects={
        "DiscountingCurves": SimpleNamespace(values={"GBP": "Yield/GBP/GBP-SONIA"}),
    })
    with pytest.raises(ExposureMarketAssemblyError, match="lacks discount curve for CHF"):
        selected_native_discount_references({"inccy": role}, currencies={"CHF"}, config_root=ET.Element("CurveConfiguration"))

@pytest.mark.parametrize("reference,extra,diagnostic", [
    ("Yield/EUR/EUR-LOCAL", "", "currency differs from its role"),
    ("Yield/USD/EUR-LOCAL", "", "currency differs from its configured curve"),
    ("Yield/USD/ABSENT", "", "missing or duplicate curve configuration"),
    ("Yield/USD/USD-SOFR", "<YieldCurve><CurveId>USD-SOFR</CurveId><Currency>USD</Currency></YieldCurve>",
     "missing or duplicate curve configuration"),
])
def test_native_discount_selection_validates_role_reference_and_unique_config(reference, extra, diagnostic):
    config = ET.fromstring(f"""<CurveConfiguration><YieldCurves>
        <YieldCurve><CurveId>USD-SOFR</CurveId><Currency>USD</Currency></YieldCurve>
        <YieldCurve><CurveId>EUR-LOCAL</CurveId><Currency>EUR</Currency></YieldCurve>
        {extra}</YieldCurves></CurveConfiguration>""")
    role = SimpleNamespace(objects={
        "DiscountingCurves": SimpleNamespace(values={"USD": reference}),
    })
    with pytest.raises(ExposureMarketAssemblyError, match=diagnostic):
        selected_native_discount_references({"inccy": role}, currencies={"USD"}, config_root=config)


def test_native_discount_selection_accepts_alternate_configured_currency_curve():
    config = ET.fromstring("""<CurveConfiguration><YieldCurves>
        <YieldCurve><CurveId>USD-ALTERNATE</CurveId><Currency>USD</Currency></YieldCurve>
        </YieldCurves></CurveConfiguration>""")
    role = SimpleNamespace(objects={
        "DiscountingCurves": SimpleNamespace(values={"USD": "Yield/USD/USD-ALTERNATE"}),
    })
    assert selected_native_discount_references(
        {"inccy": role}, currencies={"USD"}, config_root=config,
    ) == {"USD": "Yield/USD/USD-ALTERNATE"}

def test_no_fallback_currencies_do_not_resolve_an_inccy_role(tmp_path):
    assert selected_native_discount_references(
        {}, tmp_path / "absent-market.xml", set(), config_root=ET.Element("CurveConfiguration"),
    ) == {}
