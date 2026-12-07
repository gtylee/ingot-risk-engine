"""Small XML contracts for the pinned MinimalSetup quote-target adapter."""
from datetime import date
from math import exp, sqrt

import QuantLib as ql
import pytest

from ingot.adapters.model_inputs.minimal_setup_quotes import (
    resolve_minimal_setup_eur_swaption_basket,
)
from ingot.adapters.model_inputs.minimal_setup import MinimalSetupRunModelContext
from ingot.adapters.source_binding import bind_source_file
from ingot.curve_views import ContinuousCurveView


ASOF=date(2016,2,5)


def curve(rate, name):
    return ContinuousCurveView(ASOF,"ACT/360","FlatForward",30.,name,
                               lambda d:(d-ASOF).days/360.,lambda t:exp(-rate*t),
                               ((0.,1.),(30.,exp(-30*rate))))


def inputs(tmp_path):
    data={
        "ore.xml":"<ORE><Setup><Parameter name='asofDate'>2016-02-05</Parameter></Setup><Markets><Parameter name='pricing'>libor</Parameter><Parameter name='lgmcalibration'>libor</Parameter></Markets></ORE>",
        "simulation.xml":"<Simulation><Parameters><Scenario>Simple</Scenario><Calendar>EUR</Calendar><Grid>1,6M</Grid><Sequence>SobolBrownianBridge</Sequence><Seed>42</Seed><Samples>1000</Samples></Parameters><CrossAssetModel><DomesticCcy>EUR</DomesticCcy><Currencies><Currency>EUR</Currency></Currencies><BootstrapTolerance>0.0001</BootstrapTolerance><InterestRateModels><LGM ccy='EUR'><CalibrationType>Bootstrap</CalibrationType><Volatility><VolatilityType>Hagan</VolatilityType></Volatility><Reversion><ReversionType>HullWhite</ReversionType></Reversion><CalibrationSwaptions><Expiries>1Y,2Y,4Y,6Y,8Y,10Y,12Y,14Y,16Y,18Y,19Y</Expiries><Terms>19Y,18Y,16Y,14Y,12Y,10Y,8Y,6Y,4Y,2Y,1Y</Terms></CalibrationSwaptions></LGM></InterestRateModels></CrossAssetModel></Simulation>",
        "todaysmarket.xml":"<TodaysMarket><Configuration id='default'><DiscountingCurvesId>default</DiscountingCurvesId><YieldCurvesId>default</YieldCurvesId></Configuration><DiscountingCurves id='default'><DiscountingCurve currency='EUR'>Yield/EUR/EUR1D</DiscountingCurve></DiscountingCurves><IndexForwardingCurves id='default'><Index name='EUR-EURIBOR-6M'>Yield/EUR/EUR6M</Index><Index name='EUR-EONIA'>Yield/EUR/EUR1D</Index></IndexForwardingCurves><SwapIndexCurves id='default'><SwapIndex name='EUR-CMS-1Y'><Discounting>EUR-EONIA</Discounting></SwapIndex><SwapIndex name='EUR-CMS-30Y'><Discounting>EUR-EONIA</Discounting></SwapIndex></SwapIndexCurves><SwaptionVolatilities id='default'><SwaptionVolatility currency='EUR'>SwaptionVolatility/EUR/EUR_SWPTN</SwaptionVolatility></SwaptionVolatilities></TodaysMarket>",
        "curveconfig.xml":"<CurveConfiguration><SwaptionVolatilities><SwaptionVolatility><CurveId>EUR_SWPTN</CurveId><Dimension>ATM</Dimension><VolatilityType>Lognormal</VolatilityType><Extrapolation>Flat</Extrapolation><DayCounter>Actual/365 (Fixed)</DayCounter><Calendar>TARGET</Calendar><BusinessDayConvention>Following</BusinessDayConvention><OptionTenors>1Y</OptionTenors><SwapTenors>1Y</SwapTenors><ShortSwapIndexBase>EUR-CMS-1Y</ShortSwapIndexBase><SwapIndexBase>EUR-CMS-30Y</SwapIndexBase></SwaptionVolatility></SwaptionVolatilities></CurveConfiguration>",
        "conventions.xml":"<Conventions><SwapIndex><Id>EUR-CMS-1Y</Id><Conventions>EUR-6M-SWAP-CONVENTIONS</Conventions></SwapIndex><SwapIndex><Id>EUR-CMS-30Y</Id><Conventions>EUR-6M-SWAP-CONVENTIONS</Conventions></SwapIndex><Swap><Id>EUR-6M-SWAP-CONVENTIONS</Id><FixedCalendar>TARGET</FixedCalendar><FixedFrequency>Annual</FixedFrequency><FixedConvention>MF</FixedConvention><FixedDayCounter>A365</FixedDayCounter><Index>EUR-EURIBOR-6M</Index></Swap></Conventions>",
        "market_20160205_flat.txt":"20160205 SWAPTION/RATE_LNVOL/EUR/1Y/1Y/ATM 0.1\n",
    }
    for name,contents in data.items(): (tmp_path/name).write_text(contents)
    return tmp_path


def test_available_raw_lognormal_quote_becomes_independent_ql_target(tmp_path):
    root=inputs(tmp_path)
    basket=resolve_minimal_setup_eur_swaption_basket(root,curve(.02,"discount"),curve(.021,"projection"))
    target=basket.market_basket.targets[0]
    inst=target.instrument
    assert (inst.quote.expiry,inst.quote.swap_start,inst.quote.swap_end)==(
        date(2017,2,6),date(2017,2,8),date(2036,2,8))
    assert target.volatility_type=="lognormal"
    assert basket.discount_curve_id=="Yield/EUR/EUR1D"
    assert basket.projection_curve_id=="Yield/EUR/EUR6M"
    assert "not source-verified" in basket.curve_binding
    assert len(basket.requested_tenors)==11
    assert basket.requested_tenors[0]==("1Y","19Y")
    assert basket.requested_tenors[-1]==("19Y","1Y")
    ql_price=ql.blackFormula(ql.Option.Call,inst.forward,inst.forward,
                             .1*sqrt(inst.quote_expiry_time),inst.annuity)
    assert abs(ql_price-target.target_price)<1e-15
    assert abs(inst.target_price-ql_price)<1e-12
    assert len(basket.source_hashes)==6 and all(len(digest)==64 for _,digest in basket.source_hashes)
    assert len(basket.instruments)==len(basket.requested_tenors)==11
    assert basket.surface_policy=="constant-lognormal-ATM-flat-extrapolation"
    for target,point in zip(basket.market_basket.targets,basket.evaluated_points):
        instrument=target.instrument
        expiry,term,expiry_date,vol,target_price,selected_index=point
        assert (expiry,term) in basket.requested_tenors
        assert expiry_date==instrument.quote.expiry and vol==.1
        assert abs(instrument.target_price-target_price)<1e-12
        assert instrument.quote.provenance.startswith(basket.source_quote_id)
        assert selected_index==("EUR-CMS-1Y" if term=="1Y" else "EUR-CMS-30Y")


def test_swaption_basket_reuses_the_source_bound_model_context(tmp_path, monkeypatch):
    root = inputs(tmp_path)
    context = MinimalSetupRunModelContext(
        bind_source_file(root / "simulation.xml", "simulation.xml"))
    import ingot.adapters.model_inputs.minimal_setup_quotes as quote_module

    def unexpected_parse(*_args, **_kwargs):
        raise AssertionError("swaption basket reparsed simulation.xml outside its run context")

    parse_xml = quote_module.ET.fromstring

    def reject_simulation_xml(contents, *args, **kwargs):
        raw = contents.encode() if isinstance(contents, str) else contents
        if b"<Simulation>" in raw:
            raise AssertionError("swaption basket reparsed simulation.xml as raw XML")
        return parse_xml(contents, *args, **kwargs)

    monkeypatch.setattr(
        "ingot.adapters.model_inputs.minimal_setup.parse_ore_simulation_model",
        unexpected_parse,
    )
    monkeypatch.setattr(quote_module.ET, "fromstring", reject_simulation_xml)
    basket = resolve_minimal_setup_eur_swaption_basket(
        root, curve(.02, "discount"), curve(.021, "projection"),
        model_context=context,
    )
    assert basket.requested_tenors[0] == ("1Y", "19Y")
    assert basket.requested_tenors[-1] == ("19Y", "1Y")


def test_selected_market_role_supplies_curve_and_volatility_ids(tmp_path):
    root = inputs(tmp_path)
    market = root / "todaysmarket.xml"
    market.write_text(
        market.read_text()
        .replace("Yield/EUR/EUR1D", "Yield/EUR/ALT1D")
        .replace("Yield/EUR/EUR6M", "Yield/EUR/ALT6M")
        .replace("SwaptionVolatility/EUR/EUR_SWPTN",
                 "SwaptionVolatility/EUR/ALT_SWPTN"))
    curve_config = root / "curveconfig.xml"
    curve_config.write_text(curve_config.read_text().replace(
        "<CurveId>EUR_SWPTN</CurveId>", "<CurveId>ALT_SWPTN</CurveId>"))

    basket = resolve_minimal_setup_eur_swaption_basket(
        root, curve(.02, "discount"), curve(.021, "projection"))

    assert basket.discount_curve_id == "Yield/EUR/ALT1D"
    assert basket.projection_curve_id == "Yield/EUR/ALT6M"


def test_missing_quote_or_wrong_curve_binding_fails_closed(tmp_path):
    root=inputs(tmp_path)
    (root/"market_20160205_flat.txt").write_text("20160205 SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM 0.0015\n")
    with pytest.raises(ValueError,match="one selected swaption quote"):
        resolve_minimal_setup_eur_swaption_basket(root,curve(.02,"discount"),curve(.021,"projection"))
    root=inputs(tmp_path)
    wrong=ContinuousCurveView(date(2016,2,6),"ACT/360","FlatForward",5.,"wrong",
                              lambda d:(d-date(2016,2,6)).days/360.,lambda t:exp(-.02*t))
    with pytest.raises(ValueError,match="share the source asof"):
        resolve_minimal_setup_eur_swaption_basket(root,wrong,curve(.021,"projection"))
    config=root/"curveconfig.xml"
    config.write_text(config.read_text().replace("<Extrapolation>Flat</Extrapolation>",
                                                 "<Extrapolation>Linear</Extrapolation>"))
    with pytest.raises(ValueError,match="Extrapolation=Flat"):
        resolve_minimal_setup_eur_swaption_basket(root,curve(.02,"discount"),curve(.021,"projection"))


def test_all_eleven_at_par_targets_match_independent_ql_swaption_helpers(tmp_path):
    resolved=resolve_minimal_setup_eur_swaption_basket(inputs(tmp_path),curve(.02,"discount"),curve(.021,"projection"))
    original=ql.Settings.instance().evaluationDate
    original_at_par=ql.IborCoupon.usingAtParCoupons()
    try:
        ql.IborCoupon.createAtParCoupons()
        asof=ql.Date(5,2,2016)
        ql.Settings.instance().evaluationDate=asof
        discount=ql.YieldTermStructureHandle(ql.FlatForward(asof,.02,ql.Actual360(),ql.Continuous))
        projection=ql.YieldTermStructureHandle(ql.FlatForward(asof,.021,ql.Actual360(),ql.Continuous))
        index=ql.Euribor6M(projection)
        for target,(expiry,term,expiry_date,vol,target_price,selected_index) in zip(resolved.market_basket.targets,resolved.evaluated_points):
            instrument=target.instrument
            helper=ql.SwaptionHelper(ql.Period(expiry),ql.Period(term),
                                     ql.QuoteHandle(ql.SimpleQuote(vol)),index,
                                     ql.Period(1,ql.Years),ql.Actual365Fixed(),ql.Actual360(),
                                     discount,ql.BlackCalibrationHelper.PriceError,
                                     ql.nullDouble(),1.,ql.ShiftedLognormal)
            underlying=helper.swaption().underlying()
            pydate=lambda d:date(d.year(),d.month(),d.dayOfMonth())
            assert pydate(helper.swaptionExpiryDate())==expiry_date
            assert tuple(pydate(c.date()) for c in underlying.fixedLeg())==instrument.schedule.payment_dates
            assert tuple(pydate(c.date()) for c in underlying.floatingLeg())==tuple(c.payment_date for c in instrument.floating_schedule)
            assert abs(abs(underlying.fixedLegBPS())/1e-4-instrument.annuity)<1e-12
            assert abs(helper.swaptionStrike()-instrument.forward)<1e-12
            assert abs(helper.marketValue()-target_price)<1e-12
    finally:
        ql.Settings.instance().evaluationDate=original
        if original_at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()


@pytest.mark.parametrize("filename,old,new,expected",[
    ("simulation.xml","</CalibrationSwaptions>","<Strikes>0.01</Strikes></CalibrationSwaptions>","configured ATM calibration points"),
    ("curveconfig.xml","<SwapIndexBase>EUR-CMS-30Y</SwapIndexBase>","<SwapIndexBase>EUR-CMS-1Y</SwapIndexBase>","SwapIndexBase=EUR-CMS-30Y"),
    ("todaysmarket.xml","<Discounting>EUR-EONIA</Discounting>","<Discounting>EUR-EURIBOR-6M</Discounting>","Discounting=EUR-EONIA"),
    ("conventions.xml","<Conventions>EUR-6M-SWAP-CONVENTIONS</Conventions>","<Conventions>EUR-3M-SWAP-CONVENTIONS</Conventions>","Conventions=EUR-6M-SWAP-CONVENTIONS"),
    ("todaysmarket.xml","SwaptionVolatility/EUR/EUR_SWPTN","SwaptionVolatility/EUR/OTHER","selected swaption volatility configuration is missing"),
    ("todaysmarket.xml","<DiscountingCurvesId>default</DiscountingCurvesId>","<DiscountingCurvesId>other</DiscountingCurvesId>","selected lgmcalibration market role requires Yield/EUR"),
    ("ore.xml","<Parameter name='lgmcalibration'>libor</Parameter>","<Parameter name='lgmcalibration'>other</Parameter>","selected EUR calibration market role differs"),
])
def test_material_selection_mutations_are_rejected(tmp_path,filename,old,new,expected):
    root=inputs(tmp_path)
    file=root/filename
    assert old in file.read_text()
    file.write_text(file.read_text().replace(old,new,1))
    with pytest.raises(ValueError,match=expected):
        resolve_minimal_setup_eur_swaption_basket(root,curve(.02,"discount"),curve(.021,"projection"))
