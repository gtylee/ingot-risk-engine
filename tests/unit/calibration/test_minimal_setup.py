"""Small XML contracts for the pinned MinimalSetup quote-target adapter."""
from datetime import date
from math import exp, sqrt

import QuantLib as ql
import pytest

from ingot.calibration.minimal_setup import build_minimal_eur_quote_target, build_minimal_eur_surface_basket
from ingot.curve_views import ContinuousCurveView


ASOF=date(2016,2,5)


def curve(rate, name):
    return ContinuousCurveView(ASOF,"ACT/360","FlatForward",30.,name,
                               lambda d:(d-ASOF).days/360.,lambda t:exp(-rate*t),
                               ((0.,1.),(30.,exp(-30*rate))))


def inputs(tmp_path):
    data={
        "ore.xml":"<ORE><Setup><Parameter name='asofDate'>2016-02-05</Parameter></Setup><Markets><Parameter name='lgmcalibration'>libor</Parameter></Markets></ORE>",
        "simulation.xml":"<Simulation><CrossAssetModel><DomesticCcy>EUR</DomesticCcy><InterestRateModels><LGM ccy='EUR'><CalibrationType>Bootstrap</CalibrationType><Volatility><VolatilityType>Hagan</VolatilityType></Volatility><Reversion><ReversionType>HullWhite</ReversionType></Reversion><CalibrationSwaptions><Expiries>1Y,2Y,4Y,6Y,8Y,10Y,12Y,14Y,16Y,18Y,19Y</Expiries><Terms>19Y,18Y,16Y,14Y,12Y,10Y,8Y,6Y,4Y,2Y,1Y</Terms></CalibrationSwaptions></LGM></InterestRateModels></CrossAssetModel></Simulation>",
        "todaysmarket.xml":"<TodaysMarket><DiscountingCurves id='default'><DiscountingCurve currency='EUR'>Yield/EUR/EUR1D</DiscountingCurve></DiscountingCurves><IndexForwardingCurves id='default'><Index name='EUR-EURIBOR-6M'>Yield/EUR/EUR6M</Index></IndexForwardingCurves></TodaysMarket>",
        "curveconfig.xml":"<CurveConfiguration><SwaptionVolatilities><SwaptionVolatility><CurveId>EUR_SWPTN</CurveId><Dimension>ATM</Dimension><VolatilityType>Lognormal</VolatilityType><Extrapolation>Flat</Extrapolation><DayCounter>Actual/365 (Fixed)</DayCounter><Calendar>TARGET</Calendar><BusinessDayConvention>Following</BusinessDayConvention><OptionTenors>1Y</OptionTenors><SwapTenors>1Y</SwapTenors></SwaptionVolatility></SwaptionVolatilities></CurveConfiguration>",
        "conventions.xml":"<Conventions><Swap><Id>EUR-6M-SWAP-CONVENTIONS</Id><FixedCalendar>TARGET</FixedCalendar><FixedFrequency>Annual</FixedFrequency><FixedConvention>MF</FixedConvention><FixedDayCounter>A365</FixedDayCounter><Index>EUR-EURIBOR-6M</Index></Swap></Conventions>",
        "market_20160205_flat.txt":"20160205 SWAPTION/RATE_LNVOL/EUR/1Y/1Y/ATM 0.1\n",
    }
    for name,contents in data.items(): (tmp_path/name).write_text(contents)
    return tmp_path


def test_available_raw_lognormal_quote_becomes_independent_ql_target(tmp_path):
    root=inputs(tmp_path)
    target=build_minimal_eur_quote_target(root,curve(.02,"discount"),curve(.021,"projection"))
    inst=target.instrument
    assert (inst.quote.expiry,inst.quote.swap_start,inst.quote.swap_end)==(
        date(2017,2,6),date(2017,2,8),date(2018,2,8))
    assert target.source_volatility_type=="Lognormal"
    assert target.discount_curve_id=="Yield/EUR/EUR1D"
    assert target.projection_curve_id=="Yield/EUR/EUR6M"
    assert len(target.requested_basket)==11
    assert target.requested_basket[0]==("1Y","19Y")
    assert target.requested_basket[-1]==("19Y","1Y")
    ql_price=ql.blackFormula(ql.Option.Call,inst.forward,inst.forward,
                             .1*sqrt(inst.quote_expiry_time),inst.annuity)
    assert abs(ql_price-target.quantlib_target_price)<1e-15
    assert abs(inst.target_price-ql_price)<1e-12
    assert len(target.source_hashes)==6 and all(len(digest)==64 for _,digest in target.source_hashes)
    basket=build_minimal_eur_surface_basket(root,curve(.02,"discount"),curve(.021,"projection"))
    assert len(basket.instruments)==len(target.requested_basket)==11
    assert basket.surface_type=="QuantLib ConstantSwaptionVolatility"
    for instrument,point in zip(basket.instruments,basket.evaluated_points):
        expiry,term,expiry_date,vol,target_price=point
        assert (expiry,term) in target.requested_basket
        assert expiry_date==instrument.quote.expiry and vol==.1
        assert abs(instrument.target_price-target_price)<1e-12
        assert target.instrument.quote.provenance in instrument.quote.provenance


def test_missing_quote_or_wrong_curve_binding_fails_closed(tmp_path):
    root=inputs(tmp_path)
    (root/"market_20160205_flat.txt").write_text("20160205 SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM 0.0015\n")
    with pytest.raises(ValueError,match="missing raw EUR"):
        build_minimal_eur_quote_target(root,curve(.02,"discount"),curve(.021,"projection"))
    root=inputs(tmp_path)
    wrong=ContinuousCurveView(date(2016,2,6),"ACT/360","FlatForward",5.,"wrong",
                              lambda d:(d-date(2016,2,6)).days/360.,lambda t:exp(-.02*t))
    with pytest.raises(ValueError,match="as-of date"):
        build_minimal_eur_quote_target(root,wrong,curve(.021,"projection"))
    config=root/"curveconfig.xml"
    config.write_text(config.read_text().replace("<Extrapolation>Flat</Extrapolation>",
                                                 "<Extrapolation>Linear</Extrapolation>"))
    with pytest.raises(ValueError,match="Extrapolation=Flat"):
        build_minimal_eur_surface_basket(root,curve(.02,"discount"),curve(.021,"projection"))
