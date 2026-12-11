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


def test_resettable_basis_accepts_already_built_non_helper_discount_role(tmp_path):
    """The selected inccy discount is a handle, not a projection helper recipe."""
    config = tmp_path / "curveconfig.xml"
    conventions = tmp_path / "conventions.xml"
    market = tmp_path / "market.txt"
    config.write_text("""<CurveConfiguration><YieldCurves>
      <YieldCurve><CurveId>foreign-native</CurveId><Currency>EUR</Currency>
        <Segments><IborFallback><Type>Ibor Fallback</Type><IborIndex>EUR-EONIA</IborIndex>
          <RfrIndex>EUR-ESTER</RfrIndex><RfrCurve>Yield/EUR/foreign-projection</RfrCurve>
        </IborFallback></Segments>
      </YieldCurve>
      <YieldCurve><CurveId>foreign-projection</CurveId><Currency>EUR</Currency>
        <DiscountCurve>foreign-projection</DiscountCurve><Segments><Simple><Type>Deposit</Type>
          <Quotes><Quote>MM/RATE/EUR/ESTER/0D/1D</Quote></Quotes><Conventions>eur-on</Conventions>
        </Simple></Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
        <InterpolationMethod>LogLinear</InterpolationMethod><InterpolationVariable>Discount</InterpolationVariable>
      </YieldCurve>
      <YieldCurve><CurveId>domestic-projection</CurveId><Currency>USD</Currency>
        <DiscountCurve>domestic-projection</DiscountCurve><Segments><Simple><Type>Deposit</Type>
          <Quotes><Quote>MM/RATE/USD/SOFR/0D/1D</Quote></Quotes><Conventions>usd-on</Conventions>
        </Simple></Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
        <InterpolationMethod>LogLinear</InterpolationMethod><InterpolationVariable>Discount</InterpolationVariable>
      </YieldCurve>
      <YieldCurve><CurveId>cross-discount</CurveId><Currency>USD</Currency><Segments>
        <CrossCurrency><Type>FX Forward</Type><Quotes>
          <Quote>FXFWD/RATE/EUR/USD/ON</Quote><Quote>FXFWD/RATE/EUR/USD/TN</Quote>
          <Quote>FXFWD/RATE/EUR/USD/1Y</Quote></Quotes>
          <Conventions>pair-fx</Conventions><DiscountCurve/><SpotRate>FX/RATE/EUR/USD</SpotRate>
        </CrossCurrency>
        <CrossCurrency><Type>Cross Currency Basis Swap</Type><Quotes>
          <Quote>CC_BASIS_SWAP/BASIS_SPREAD/USD/1D/EUR/1D/2Y</Quote>
        </Quotes><Conventions>pair-ccs</Conventions><DiscountCurve/><SpotRate>FX/RATE/EUR/USD</SpotRate>
          <ProjectionCurveDomestic>domestic-projection</ProjectionCurveDomestic>
          <ProjectionCurveForeign>foreign-projection</ProjectionCurveForeign>
        </CrossCurrency>
      </Segments><YieldCurveDayCounter>A365</YieldCurveDayCounter>
      <InterpolationMethod>LogLinear</InterpolationMethod><InterpolationVariable>Discount</InterpolationVariable>
      <Extrapolation>true</Extrapolation></YieldCurve>
    </YieldCurves></CurveConfiguration>""")
    conventions.write_text("""<Conventions>
      <Deposit><Id>eur-on</Id><IndexBased>true</IndexBased><Index>EUR-ESTER</Index></Deposit>
      <Deposit><Id>usd-on</Id><IndexBased>true</IndexBased><Index>USD-SOFR</Index></Deposit>
      <FX><Id>pair-fx</Id><SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
        <SpotDays>2</SpotDays><AdvanceCalendar>TARGET,US</AdvanceCalendar><Convention>MF</Convention>
        <PointsFactor>10000</PointsFactor><SpotRelative>true</SpotRelative></FX>
      <CrossCurrencyBasis><Id>pair-ccs</Id><FlatIndex>USD-SOFR</FlatIndex><SpreadIndex>EUR-ESTER</SpreadIndex>
        <SettlementDays>2</SettlementDays><SettlementCalendar>TARGET,US</SettlementCalendar>
        <RollConvention>MF</RollConvention><IsResettable>true</IsResettable>
        <FlatIndexIsResettable>true</FlatIndexIsResettable><FlatTenor>3M</FlatTenor><SpreadTenor>3M</SpreadTenor>
      </CrossCurrencyBasis></Conventions>""")
    market.write_text("""20250210 FXFWD/RATE/EUR/USD/ON 0.5
20250210 FXFWD/RATE/EUR/USD/TN 0.5
20250210 FXFWD/RATE/EUR/USD/1Y 180
20250210 CC_BASIS_SWAP/BASIS_SPREAD/USD/1D/EUR/1D/2Y -0.0002
""")
    asof = date(2025, 2, 10)
    qdate = ql.Date.from_date(asof)
    curves = {
        "Yield/EUR/foreign-native": ql.FlatForward(qdate, 0.023, ql.Actual365Fixed()),
        "Yield/EUR/foreign-projection": ql.FlatForward(qdate, 0.022, ql.Actual365Fixed()),
        "Yield/USD/domestic-projection": ql.FlatForward(qdate, 0.04, ql.Actual365Fixed()),
    }
    spot = CcsFxSpot("FX/EUR/USD", "EURUSD", "FX/RATE/EUR/USD", 1.03)
    def build(native_refs, available=curves):
        return build_selected_fx_forward_curve(
            reference="Yield/USD/cross-discount", asof=asof, curve_config_file=config,
            conventions_file=conventions, market_file=market, available_curves=available,
            selected_spots={"FX/EUR/USD": spot}, native_discount_references=native_refs,
        )

    chosen = {"EUR": "Yield/EUR/foreign-native"}
    result = build(chosen)
    assert len(result.pillars) == 4
    assert max(abs(p.residual) for p in result.pillars) < 1e-8
    assert len(result.curve.dates()) == 5
    with pytest.raises((UnsupportedInputError, ValueError), match="discount roles are inconsistent"):
        build(chosen, {k: v for k, v in curves.items() if k != chosen["EUR"]})

    # The explicit and inccy selections must yield the same curve. Selecting
    # a different same-currency discount merely by projection identity must not.
    alternate = build({"EUR": "Yield/EUR/foreign-projection"})
    assert abs(alternate.curve.discount(alternate.curve.maxDate())
               - result.curve.discount(result.curve.maxDate())) > 1e-4
    tree = ET.parse(config)
    for segment in tree.findall(".//YieldCurve[CurveId='cross-discount']/Segments/CrossCurrency"):
        segment.find("DiscountCurve").text = "foreign-native"
    tree.write(config)
    explicit = build({})
    assert explicit.curve.discount(explicit.curve.maxDate()) == result.curve.discount(result.curve.maxDate())

    # Explicit FX discount and independently selected basis discount can differ.
    tree.find(".//YieldCurve[CurveId='cross-discount']/Segments/CrossCurrency[Type='Cross Currency Basis Swap']/DiscountCurve").text = None
    tree.write(config)
    assert selected_fx_forward_known_currencies(
        tree.getroot(), {"Yield/USD/cross-discount"}) == {"EUR"}
    different_basis = build({"EUR": "Yield/EUR/foreign-projection"})
    assert different_basis.curve.discount(different_basis.curve.maxDate()) != result.curve.discount(result.curve.maxDate())
    with pytest.raises(UnsupportedInputError, match="basis curve requires the EUR inCcy discount curve"):
        build({})
