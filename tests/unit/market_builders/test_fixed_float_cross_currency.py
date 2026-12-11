from datetime import date
from pathlib import Path

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import (
    build_ccs_source_yield_curve,
)
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period
from ingot.market_builders.fixed_float_cross_currency import (
    FixedFloatCCSQuote, bootstrap_fixed_float_ccs_curve,
)


def _build(rate: float, tenor_years: int = 2):
    asof = ql.Date(5, ql.February, 2016)
    ql.Settings.instance().evaluationDate = asof
    cal = ql.JointCalendar(
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom(), ql.Turkey())
    usd = ql.FlatForward(asof, 0.02, ql.Actual365Fixed())
    usd.enableExtrapolation()
    index = ql.USDLibor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(usd))
    quote_key = f"CC_FIX_FLOAT_SWAP/RATE/USD/3M/TRY/1Y/{tenor_years}Y"
    return bootstrap_fixed_float_ccs_curve(
        curve_id="TRY-IN-USD", asof=asof,
        quotes=(FixedFloatCCSQuote(quote_key, ql.Period(tenor_years, ql.Years), rate),),
        spot=2.9, fixed_currency="TRY", float_currency="USD",
        fixed_frequency=ql.Annual, fixed_day_counter=ql.Actual360(),
        fixed_convention=ql.Following, payment_calendar=cal, settlement_days=2,
        float_index=index, float_projection_curve=usd, float_discount_curve=usd,
        curve_day_counter=ql.Actual365Fixed(), base_currency="TRY")


def test_fixed_float_helper_calibrates_and_quote_bump_moves_pillar():
    base = _build(0.105)
    bumped = _build(0.1051)
    pillar = ql.Date(9, ql.February, 2018)
    assert base.pillars == (date(2018, 2, 9),)
    assert abs(base.curve.discount(pillar) - 0.8) > 1e-3
    assert bumped.curve.discount(pillar) < base.curve.discount(pillar)
    assert base.helper_cashflows[0].helper_type == "XCCY Fix-Float Swap"
    assert len(base.helper_cashflows[0].cashflows) > 4
    assert base.helper_cashflows[0].cashflows[0].currency == "TRY"


def test_fixed_float_forecast_uses_at_par_coupon_end_date():
    result = _build(0.105, tenor_years=5)
    coupon = next(row for row in result.helper_cashflows[0].cashflows
                  if row.fixing_date == date(2019, 2, 7))
    assert coupon.accrual_start_date == date(2019, 2, 11)
    assert coupon.accrual_end_date == date(2019, 5, 9)

    asof = ql.Date(5, ql.February, 2016)
    projection = ql.FlatForward(asof, 0.02, ql.Actual365Fixed())
    index = ql.USDLibor(ql.Period(3, ql.Months),
                        ql.YieldTermStructureHandle(projection))
    fixing_date = ql.Date.from_date(coupon.fixing_date)
    value_date, end_date, accrual = ql_ibor_coupon_projection_period(
        index, fixing_date, ql.Date.from_date(coupon.accrual_end_date),
        fixing_days=index.fixingDays(), at_par=True)
    expected = (
        projection.discount(value_date) / projection.discount(end_date) - 1
    ) / accrual
    regular_tenor_forecast = index.fixing(fixing_date)
    assert abs(coupon.fixing_value - expected) < 1e-12
    assert abs(coupon.fixing_value - regular_tenor_forecast) > 1e-7


def test_fixed_float_source_xml_adapter_resolves_roles_and_quote(tmp_path: Path):
    asof = date(2016, 2, 5)
    quote_key = "CC_FIX_FLOAT_SWAP/RATE/USD/3M/TRY/1Y/2Y"
    curve_file = tmp_path / "curveconfig.xml"
    curve_file.write_text(f"""<CurveConfiguration><YieldCurves><YieldCurve>
      <CurveId>TRY-IN-USD</CurveId><Currency>TRY</Currency><DiscountCurve/>
      <InterpolationVariable>Discount</InterpolationVariable><InterpolationMethod>LogLinear</InterpolationMethod>
      <YieldCurveDayCounter>A365F</YieldCurveDayCounter><Segments><CrossCurrency>
        <Type>Cross Currency Fix Float Swap</Type><Quotes><Quote>{quote_key}</Quote></Quotes>
        <Conventions>TRY-FIX-FLOAT</Conventions><DiscountCurve>USD1D</DiscountCurve>
        <SpotRate>FX/RATE/USD/TRY</SpotRate><ProjectionCurveForeign>USD3M</ProjectionCurveForeign>
      </CrossCurrency></Segments></YieldCurve></YieldCurves></CurveConfiguration>""")
    conventions = tmp_path / "conventions.xml"
    conventions.write_text("""<Conventions>
      <FX><Id>USD-TRY-FX</Id><SpotDays>0</SpotDays><SourceCurrency>USD</SourceCurrency>
        <TargetCurrency>TRY</TargetCurrency><AdvanceCalendar>US</AdvanceCalendar>
        <SpotRelative>true</SpotRelative></FX>
      <CrossCurrencyFixFloat><Id>TRY-FIX-FLOAT</Id><SettlementDays>2</SettlementDays>
        <SettlementCalendar>US,UK,TRY</SettlementCalendar><SettlementConvention>F</SettlementConvention>
        <FixedCurrency>TRY</FixedCurrency><FixedFrequency>Annual</FixedFrequency>
        <FixedConvention>F</FixedConvention><FixedDayCounter>A360</FixedDayCounter>
        <Index>USD-LIBOR-3M</Index></CrossCurrencyFixFloat>
    </Conventions>""")
    market = tmp_path / "market.txt"
    market.write_text(f"20160205 {quote_key} 0.105\n")
    ql_asof = ql.Date.from_date(asof)
    usd = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    usd.enableExtrapolation()
    spots = {"FX/USD/TRY": CcsFxSpot(
        "FX/USD/TRY", "USDTRY", "FX/RATE/USD/TRY", 2.9)}
    result = build_ccs_source_yield_curve(
        reference="Yield/TRY/TRY-IN-USD", asof=asof,
        curve_config_file=curve_file, conventions_file=conventions,
        market_file=market, available_curves={
            "Yield/USD/USD1D": usd, "Yield/USD/USD3M": usd,
        }, selected_spots=spots, capture_cashflows=True,
    )
    assert len(result.pillars) == 1
    assert abs(result.pillars[0].residual) < 1e-8
    assert result.cashflows[0].quote_key == quote_key
    assert {row.currency for row in result.cashflows[0].cashflows} == {"USD", "TRY"}

    market.write_text(f"20160205 {quote_key} 0.1051\n")
    bumped = build_ccs_source_yield_curve(
        reference="Yield/TRY/TRY-IN-USD", asof=asof,
        curve_config_file=curve_file, conventions_file=conventions,
        market_file=market, available_curves={
            "Yield/USD/USD1D": usd, "Yield/USD/USD3M": usd,
        }, selected_spots=spots,
    )
    maturity = ql.Date.from_date(result.pillars[0].maturity)
    assert bumped.pillars[0].quote == result.pillars[0].quote + 0.0001
    assert bumped.curve.discount(maturity) < result.curve.discount(maturity)
