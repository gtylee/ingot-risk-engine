"""Pure mixed exposure source and coupon-clock contract tests."""
from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import numpy as np
import pytest

from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.capfloor.cubic_stripping import CubicOptionletGrid
from ingot.domain.cashflows import CashflowSpec
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_swap_paths import _coupon_period
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period


def _selected_gbp_overnight_surface(asof):
    from ingot.adapters.market_inputs.exposure_capfloor_surface import SelectedExposureOptionlets

    quote="CAPFLOOR/RATE_NVOL/GBP/1Y/1D/0/0/0.02"
    return SelectedExposureOptionlets(
        "GBP-SONIA","GBP","CapFloorVolatility/GBP/GBP_ON","Yield/GBP/GBP1D",
        "Yield/GBP/GBP1D",None,(quote,),"ConstantVariance",(),(),asof,
        SimpleNamespace(index="GBP-SONIA"),
    )


def test_lgm_coupon_period_uses_index_lag_not_coupon_lag():
    index=ql.GBPLibor(ql.Period("6M"))
    assert index.fixingDays()==0
    flow=CashflowSpec("new-swap", 1, 1, date(2017,2,9), date(2016,8,9), date(2017,2,9),
        .5,1e6,True,"GBP",index="GBP-LIBOR-6M",fixing_date=date(2016,8,5))
    period=_coupon_period(index,flow,2)
    a,b,t=ql_ibor_coupon_projection_period(index,ql.Date.from_date(flow.fixing_date),
                                            ql.Date.from_date(flow.accrual_end),fixing_days=2,at_par=True)
    assert (period.value_date,period.maturity_date,period.accrual)==(a.to_date(),b.to_date(),t)
    assert period.maturity_date==date(2017,2,7)
    assert period.maturity_date!=flow.accrual_end


def test_cubic_grid_uses_selected_clock_for_dynamic_time_queries():
    asof=ql.Date(5,2,2016);dc=ql.Actual360()
    dates=(asof+180,asof+360,asof+720)
    grid=CubicOptionletGrid(asof,dc,dates,tuple(dc.yearFraction(asof,d) for d in dates),
                             (.01,.02),((.005,.006),(.006,.007),(.007,.008)),())
    assert grid.volatility_at_time(.75,.015)==grid.volatility(asof+270,.015)
    with pytest.raises(ValueError,match="invalid"):
        grid.volatility_at_time(float("nan"),.015)


@pytest.mark.parametrize(("vol_type", "quote_type", "shift"), [
    ("Lognormal", "RATE_LNVOL", None),
    ("ShiftedLognormal", "RATE_SLNVOL", .03),
])
def test_public_source_selected_scenario_resolver_builds_direct_black_optionlets(
        tmp_path, vol_type, quote_type, shift):
    """Exercise selected surface routing without altering pinned Exposure inputs."""
    from ingot.products.capfloor import CapFloorContract
    from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets

    asof=date(2016, 2, 5)
    qd=ql.Date.from_date(asof)
    curve=ql.FlatForward(qd, .02, ql.Actual365Fixed())
    curve.enableExtrapolation()
    discount_ref="Yield/USD/USD1D"
    forward_ref="Yield/USD/USD3M"
    ref="CapFloorVolatility/USD/USD_CF_B"
    values={"DiscountingCurves":SimpleNamespace(values={"USD":discount_ref}),
            "IndexForwardingCurves":SimpleNamespace(values={"USD-LIBOR-3M":forward_ref}),
            "CapFloorVolatilities":SimpleNamespace(values={"USD":ref})}
    selector=SimpleNamespace(objects=values)
    pricing=SimpleNamespace(selector=selector, discount_curves={"USD":curve},
                            index_curves={"USD-LIBOR-3M":curve})
    simulation=SimpleNamespace(selector=SimpleNamespace(objects=values))
    config=tmp_path/"curveconfig.xml"
    config.write_text(f"""<CurveConfiguration>
      <YieldCurves><YieldCurve><CurveId>USD1D</CurveId><Currency>USD</Currency></YieldCurve></YieldCurves>
      <CapFloorVolatilities><CapFloorVolatility>
        <CurveId>USD_CF_B</CurveId><VolatilityType>{vol_type}</VolatilityType>
        <Extrapolation>Linear</Extrapolation><InterpolateOn>OptionletVolatilities</InterpolateOn>
        <InputType>OptionletVolatilities</InputType><TimeInterpolation>LinearFlat</TimeInterpolation>
        <StrikeInterpolation>LinearFlat</StrikeInterpolation><IncludeAtm>FALSE</IncludeAtm>
        <DayCounter>Actual/365 (Fixed)</DayCounter><Calendar>UnitedStates</Calendar>
        <BusinessDayConvention>Following</BusinessDayConvention><Tenors>1Y,2Y</Tenors>
        <Strikes>0.01,0.02</Strikes><IborIndex>USD-LIBOR-3M</IborIndex>
        <DiscountCurve>{discount_ref}</DiscountCurve></CapFloorVolatility></CapFloorVolatilities>
      </CurveConfiguration>""")
    market=tmp_path/"market.txt"
    quotes=[f"{asof:%Y%m%d} CAPFLOOR/{quote_type}/USD/{expiry}/3M/0/0/{strike} 0.20"
            for expiry in ("1Y", "2Y") for strike in ("0.01", "0.02")]
    if shift is not None:
        quotes.append(f"{asof:%Y%m%d} CAPFLOOR/SHIFT/USD/3M {shift}")
    market.write_text("\n".join(quotes)+"\n")
    simulation_file=tmp_path/"simulation.xml"
    simulation_file.write_text("""<Simulation><Market><CapFloorVolatilities>
      <Simulate>false</Simulate><ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay>
      <Currencies><Currency>USD</Currency></Currencies></CapFloorVolatilities></Market></Simulation>""")
    ore=tmp_path/"ore.xml"
    ore.write_text("<ORE><Setup><Parameter name='useAtParCouponsCurves'>Y</Parameter></Setup></ORE>")
    contract=CapFloorContract("cap", "cap", 1, asof, date(2026,2,5), 1e6,
        .02, None, "USD", "USD-LIBOR-3M", "3M", ql.UnitedStates(ql.UnitedStates.GovernmentBond),
        ql.UnitedStates(ql.UnitedStates.GovernmentBond), ql.Following, ql.ModifiedFollowing,
        ql.Following, ql.DateGeneration.Forward, False, ql.Actual360(), 2, 1., 0.)
    assembly=SimpleNamespace(asof=asof, entrypoint=ore, roles={"pricing":pricing,"simulation":simulation},
        source_files={"curveConfigFile":config,"marketDataFile":market,"simulationFile":simulation_file},
        available_curves={discount_ref:curve,forward_ref:curve}, source_sha256={"fixture":"raw"},
        assert_sources_unchanged=lambda:None)
    selected=resolve_exposure_optionlets(assembly,(contract,))["USD-LIBOR-3M"]
    surface=selected.ordinary_surface()
    assert surface.volatility_type==vol_type
    assert surface.displacement==(shift or 0.)
    assert surface.volatility(date(2017,2,5),.02)==pytest.approx(.20)


def test_public_source_selected_overnight_surface_uses_one_day_quote_tenor(tmp_path):
    from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets

    asof=date(2016, 2, 5)
    qd=ql.Date.from_date(asof)
    curve=ql.FlatForward(qd,.02,ql.Actual365Fixed())
    curve.enableExtrapolation()
    discount_ref="Yield/USD/USD1D"
    forward_ref="Yield/USD/USDON"
    ref="CapFloorVolatility/USD/USD_ON_B"
    values={"DiscountingCurves":SimpleNamespace(values={"USD":discount_ref}),
            "IndexForwardingCurves":SimpleNamespace(values={"USD-SOFR":forward_ref}),
            "CapFloorVolatilities":SimpleNamespace(values={"USD":ref})}
    selector=SimpleNamespace(objects=values)
    pricing=SimpleNamespace(selector=selector,discount_curves={"USD":curve},
        index_curves={"USD-SOFR":curve})
    simulation=SimpleNamespace(selector=SimpleNamespace(objects=values))
    config=tmp_path/"curveconfig.xml"
    config.write_text(f"""<CurveConfiguration>
      <YieldCurves><YieldCurve><CurveId>USD1D</CurveId><Currency>USD</Currency></YieldCurve></YieldCurves>
      <CapFloorVolatilities><CapFloorVolatility>
        <CurveId>USD_ON_B</CurveId><VolatilityType>Lognormal</VolatilityType>
        <Extrapolation>Linear</Extrapolation><InterpolateOn>TermVolatilities</InterpolateOn>
        <InputType>OptionletVolatilities</InputType><TimeInterpolation>LinearFlat</TimeInterpolation>
        <StrikeInterpolation>LinearFlat</StrikeInterpolation><IncludeAtm>FALSE</IncludeAtm>
        <DayCounter>Actual/360</DayCounter><Calendar>UnitedStates</Calendar>
        <BusinessDayConvention>Following</BusinessDayConvention><Tenors>1Y,2Y</Tenors>
        <Strikes>0.01,0.02</Strikes><Index>USD-SOFR</Index>
        <RateComputationPeriod>1M</RateComputationPeriod>
        <DiscountCurve>{discount_ref}</DiscountCurve></CapFloorVolatility></CapFloorVolatilities>
      </CurveConfiguration>""")
    market=tmp_path/"market.txt"
    quote_ids=[f"CAPFLOOR/RATE_LNVOL/USD/{expiry}/1D/0/0/{strike}"
               for expiry in ("1Y","2Y") for strike in ("0.01","0.02")]
    market.write_text("\n".join(f"{asof:%Y%m%d} {key} 0.20" for key in quote_ids)+"\n")
    simulation_file=tmp_path/"simulation.xml"
    simulation_file.write_text("""<Simulation><Market><CapFloorVolatilities>
      <Simulate>false</Simulate><ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay>
      <Currencies><Currency>USD</Currency></Currencies></CapFloorVolatilities></Market></Simulation>""")
    ore=tmp_path/"ore.xml"
    ore.write_text("<ORE><Setup><Parameter name='useAtParCouponsCurves'>Y</Parameter></Setup></ORE>")
    contract=SimpleNamespace(trade_id="on",index_name="USD-SOFR",currency="USD",tenor="1M",index_override=None)
    assembly=SimpleNamespace(asof=asof,entrypoint=ore,roles={"pricing":pricing,"simulation":simulation},
        source_files={"curveConfigFile":config,"marketDataFile":market,"simulationFile":simulation_file},
        available_curves={discount_ref:curve,forward_ref:curve},source_sha256={"fixture":"raw"},
        assert_sources_unchanged=lambda:None)
    selected=resolve_exposure_optionlets(assembly,(contract,))["USD-SOFR"]
    assert selected.optionlet_surface is not None
    assert selected.optionlet_surface.volatility_type=="Lognormal"
    assert selected.optionlet_surface.fixing_dates[0] > asof


def test_overnight_scenario_binding_uses_selected_surface_asof_and_lineage():
    from dataclasses import replace
    from ingot.adapters.scenario_inputs.exposure_capfloor_partition_marks import (
        _validate_overnight_scenario_source,
    )

    asof=date(2016,2,5)
    projection="Yield/GBP/GBP1D"
    volatility="CapFloorVolatility/GBP/GBP_ON"
    objects={
        "IndexForwardingCurves":SimpleNamespace(values={"GBP-SONIA":projection}),
        "CapFloorVolatilities":SimpleNamespace(values={"GBP":volatility}),
    }
    assembly=SimpleNamespace(asof=asof,roles={
        "pricing":SimpleNamespace(selector=SimpleNamespace(objects=objects)),
        "simulation":SimpleNamespace(selector=SimpleNamespace(objects=objects)),
    })
    paths=SimpleNamespace(
        identity=SimpleNamespace(clock_reference_date=asof),
        grid=SimpleNamespace(calendar_dates=(asof,date(2016,2,8))),
    )
    market=SimpleNamespace(paths=paths,
        projection_curves={"GBP-SONIA":SimpleNamespace(reference=projection,currency="GBP")})
    contract=SimpleNamespace(index_name="GBP-SONIA",currency="GBP")
    selected=_selected_gbp_overnight_surface(asof)
    # The surface intentionally has no .asof; the selected wrapper is the
    # authoritative source date and carries its raw role/quote lineage.
    _validate_overnight_scenario_source(assembly,market,contract,selected)
    with pytest.raises(UnsupportedInputError,match="market state"):
        _validate_overnight_scenario_source(
            assembly,market,contract,replace(selected,asof=date(2016,2,8)))
    with pytest.raises(UnsupportedInputError,match="market state"):
        _validate_overnight_scenario_source(
            assembly,market,contract,replace(selected,reference="CapFloorVolatility/GBP/OTHER"))


@pytest.mark.parametrize(("vol_type", "shift"), [("Lognormal", 0.), ("ShiftedLognormal", .03)])
def test_lgm_capfloor_black_scenario_mark_uses_index_rate_distribution(vol_type, shift):
    from ingot.products.capfloor import CapFloorContract
    from ingot.scenario_pricing.lgm_capfloor import price_lgm_capfloor

    asof=date(2016,2,5)
    currency_calendar=ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    contract=CapFloorContract("black-cap", "cap", 1, date(2016,5,9), date(2016,8,9), 1e6,
        .02, None, "USD", "USD-LIBOR-3M", "3M", currency_calendar, currency_calendar,
        ql.Following, ql.ModifiedFollowing, ql.Following, ql.DateGeneration.Forward,
        False, ql.Actual360(), 2, 1., 0.)
    dates=(asof,date(2016,8,9))
    market=SimpleNamespace(paths=SimpleNamespace(
        grid=SimpleNamespace(calendar_dates=dates),path_ids=(0,1,2,3)),
        cashflow_mark=lambda currency,amount,today,payment:amount)
    index=ql.USDLibor(ql.Period("3M"))
    fixings=SimpleNamespace(name="USD-LIBOR-3M",index=index,
        rate=lambda today,fixing,start,end,accrual:np.full(4,.03))
    sigma=.12
    actual=price_lgm_capfloor(contract,market,fixings,lambda *_:sigma,
        volatility_type=vol_type,displacement=shift)
    schedule=ql.Schedule(ql.Date.from_date(contract.start),ql.Date.from_date(contract.end),ql.Period("3M"),
        currency_calendar,ql.Following,ql.ModifiedFollowing,ql.DateGeneration.Forward,False)
    coupons=ql.IborLeg([1e6],schedule,index,ql.Actual360(),ql.Following,[2],[1.],[0.],
                       withIndexedCoupons=False)
    unit=ql.blackFormula(ql.Option.Call,.02,.03,sigma,1.,shift)
    expected=1e6*sum(ql.as_floating_rate_coupon(coupon).accrualPeriod()*unit for coupon in coupons)
    np.testing.assert_allclose(actual[0],expected,rtol=0,atol=1e-8)


def _overnight_optionlet_path_fixture(volatility=.15, index_name="USD-SOFR",
                                     option_type="cap", position=1.):
    from ingot.cashflows.native_path_book import OvernightOptionletPathCoupon, OvernightPathCoupon
    from ingot.cashflows.native_path_book import _ql_compounded_rate_basis
    from ingot.scenario_pricing.lgm_overnight_path_marks import price_overnight_optionlet_path_coupons
    from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings

    index=ql.Sofr() if index_name == "USD-SOFR" else ql.Sonia()
    calendar=index.fixingCalendar()
    asof=date(2024,1,2)
    qasof=ql.Date.from_date(asof)
    start=calendar.advance(qasof,1,ql.Days)
    values=[start]
    for _ in range(4):
        values.append(calendar.advance(values[-1],1,ql.Days))
    fixings=tuple(index.fixingDate(value).to_date() for value in values[:-1])
    value_dates=tuple(value.to_date() for value in values)
    weights=tuple(index.dayCounter().yearFraction(a,b) for a,b in zip(values[:-1],values[1:]))
    pay=calendar.advance(values[-1],2,ql.Days).to_date()
    last=fixings[-1]
    partial=calendar.advance(ql.Date.from_date(fixings[0]),2,ql.Days).to_date()
    dates=(asof,partial,last,pay)
    coupon_day_counter=index.dayCounter()
    coupon_accrual=float(coupon_day_counter.yearFraction(values[0],values[-1]))
    rate_basis=_ql_compounded_rate_basis(index)
    currency=index_name[:3]
    geometry=OvernightPathCoupon("ON-cap",1,1,pay,value_dates[0],value_dates[-1],
        coupon_accrual,sum(weights) if rate_basis=="index" else coupon_accrual,
        rate_basis,1_000_000.,True,currency,index_name,0.,
        fixings,value_dates,weights)
    optionlet=OvernightOptionletPathCoupon(geometry,option_type,position,.01)
    path_ids=(0,1,2,3)
    scenario_rates=np.asarray([.015,.02,.025,.03])
    market=SimpleNamespace(paths=SimpleNamespace(path_ids=path_ids,
        grid=SimpleNamespace(calendar_dates=dates)),
        projection_curves={index_name:SimpleNamespace(currency=currency,curve=object())},
        conditional_projection_curves={},
        forward_rate=lambda index,today,value,maturity,accrual:scenario_rates.copy(),
        conditional_bond=lambda currency,today,maturity,curve=None:
            np.exp(-scenario_rates*np.asarray([
                coupon_day_counter.yearFraction(ql.Date.from_date(today), ql.Date.from_date(maturity))
                ]*len(path_ids))),
        cashflow_mark=lambda currency,amount,today,payment:np.asarray(amount,dtype=float))
    settings=ql.Settings.instance()
    previous_evaluation_date=settings.evaluationDate
    settings.evaluationDate=qasof
    index_with_curve=ql.Sofr() if index_name == "USD-SOFR" else ql.Sonia()
    # LgmIndexFixings' scenario backfill is exercised against the same named
    # index contract, with the fake market serving only its path rates/bonds.
    resolver=LgmIndexFixings(market,index_name,index_with_curve,{},
                             asof_update_policy="scenario_backfill")
    queried=[]
    surface=SimpleNamespace(index=index_name,day_counter=coupon_day_counter.name(),
        volatility_type="Normal",displacement=0.,
        volatility_at_time=lambda time,strike:(queried.append(time) or volatility))
    marks=price_overnight_optionlet_path_coupons((optionlet,),dates,market,
        {index_name:resolver},{index_name:surface})["ON-cap"]
    settings.evaluationDate=previous_evaluation_date
    return marks,dates,fixings,weights,scenario_rates,queried,geometry,optionlet,market,resolver,index


def test_compounded_overnight_cap_is_intrinsic_on_last_fixing_and_zero_after_payment():
    marks,dates,fixings,weights,rates,queried,geometry,*_=_overnight_optionlet_path_fixture(0.)
    assert np.all(marks[-1]==0.)
    assert np.all(marks[2]>0.)
    # ORE has zero optionlet variance on the last fixing date, but the
    # fixing itself is still a forecast from the valuation-date curve.
    known_growth = np.prod([1. + rates * weight for weight in weights[:-1]], axis=0)
    same_day_forecast_growth = np.exp(rates * weights[-1])
    compounded = known_growth * same_day_forecast_growth
    rate=(compounded-1.)/geometry.rate_accrual
    expected=1_000_000.*geometry.accrual*np.maximum(rate-.01,0.)
    np.testing.assert_allclose(marks[2],expected,rtol=0,atol=1.e-8)


def test_compounded_overnight_cap_four_path_partial_marks_use_moving_variance_clock():
    marks,dates,fixings,weights,rates,queried,geometry,*_=_overnight_optionlet_path_fixture(.15)
    assert marks.shape==(4,4)
    assert len(set(marks[1]))>1
    assert len(queried) == 2
    # These are each one day from the moving reference, including the
    # later partially fixed coupon; the original as-of does not enter.
    dc = ql.Actual360()
    assert queried == pytest.approx([dc.yearFraction(ql.Date(2, 1, 2024), ql.Date(3, 1, 2024))] * 2)
    assert np.all(marks[-1]==0.)


def test_four_path_overnight_cap_matches_native_quantlib_pricer_at_partial_fixing_date():
    marks,dates,fixing_dates,weights,rates,queried,geometry,optionlet,market,resolver,index = (
        _overnight_optionlet_path_fixture(.15))
    today=dates[1]
    qtoday=ql.Date.from_date(today)
    settings=ql.Settings.instance()
    previous=settings.evaluationDate
    previous_enforce=settings.enforcesTodaysHistoricFixings
    actual=[]
    try:
        settings.evaluationDate=qtoday
        settings.enforcesTodaysHistoricFixings=False
        for path,rate in enumerate(rates):
            curve=ql.FlatForward(ql.Date.from_date(geometry.accrual_start),float(rate),
                                 ql.Actual360(),ql.Continuous)
            qindex=ql.Sofr(ql.YieldTermStructureHandle(curve))
            historical=[]
            for i,fixing in enumerate(fixing_dates):
                if fixing <= today:
                    value=resolver.rate(today,fixing,geometry.value_dates[i],
                        geometry.value_dates[i+1],weights[i])[path]
                    historical.append((ql.Date.from_date(fixing),float(value)))
            if historical:
                qindex.addFixings([d for d,_ in historical],[v for _,v in historical])
            coupon=ql.OvernightIndexedCoupon(ql.Date.from_date(geometry.pay_date),geometry.notional,
                ql.Date.from_date(geometry.accrual_start),ql.Date.from_date(geometry.accrual_end),
                qindex,1.,0.,dayCounter=ql.Actual360())
            vol=ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
                qtoday,qindex.fixingCalendar(),ql.Following,.15,ql.Actual360(),ql.Normal))
            pricer=ql.BlackCompoundingOvernightIndexedCouponPricer(vol,False)
            capped=ql.CappedFlooredOvernightIndexedCoupon(coupon,.01,ql.nullDouble(),True,False)
            capped.setPricer(pricer)
            actual.append(capped.rate()*geometry.notional*geometry.accrual)
            qindex.clearFixings()
    finally:
        settings.evaluationDate=previous
        settings.enforcesTodaysHistoricFixings=previous_enforce
    np.testing.assert_allclose(marks[1],actual,rtol=2.e-4,atol=1.e-2)


@pytest.mark.parametrize(("index_name", "option_type", "position"), [
    ("USD-SOFR", "cap", 1.),
    ("GBP-SONIA", "floor", -1.),
])
def test_overnight_optionlet_native_raw_and_deflated_marks_cover_fixing_boundaries(
        index_name, option_type, position):
    """Check pre-fixing, partial, fully fixed, and paid states on two supported indices."""
    from ingot.scenario_pricing.lgm_overnight_path_marks import price_overnight_optionlet_path_coupons

    marks, dates, fixing_dates, weights, rates, _, geometry, optionlet, market, resolver, _ = (
        _overnight_optionlet_path_fixture(.15, index_name, option_type, position))
    currency = index_name[:3]
    ql_index_type = ql.Sofr if index_name == "USD-SOFR" else ql.Sonia
    native_raw = np.zeros_like(marks)
    native_deflated = np.zeros_like(marks)
    discount_rate = .025
    settings = ql.Settings.instance()
    previous, enforce = settings.evaluationDate, settings.enforcesTodaysHistoricFixings
    try:
        settings.enforcesTodaysHistoricFixings = False
        for row, today in enumerate(dates):
            if geometry.pay_date <= today:
                continue
            settings.evaluationDate = ql.Date.from_date(today)
            for path, rate in enumerate(rates):
                index_day_counter = ql_index_type().dayCounter()
                curve = ql.FlatForward(ql.Date.from_date(today), float(rate), index_day_counter)
                index = ql_index_type(ql.YieldTermStructureHandle(curve))
                history = []
                for i, fixing in enumerate(fixing_dates):
                    if fixing <= today:
                        value = resolver.rate(today, fixing, geometry.value_dates[i],
                                              geometry.value_dates[i + 1], weights[i])[path]
                        history.append((ql.Date.from_date(fixing), float(value)))
                if history:
                    index.addFixings([day for day, _ in history], [value for _, value in history])
                coupon = ql.OvernightIndexedCoupon(
                    ql.Date.from_date(geometry.pay_date), geometry.notional,
                    ql.Date.from_date(geometry.accrual_start),
                    ql.Date.from_date(geometry.accrual_end), index, 1., 0.,
                    dayCounter=index.dayCounter())
                vol = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
                    ql.Date.from_date(today), index.fixingCalendar(), ql.Following,
                    .15, index.dayCounter(), ql.Normal))
                pricer = ql.BlackCompoundingOvernightIndexedCouponPricer(vol, False)
                cap = option_type == "cap"
                capped = ql.CappedFlooredOvernightIndexedCoupon(
                    coupon, .01 if cap else ql.nullDouble(),
                    ql.nullDouble() if cap else .01, True, False)
                capped.setPricer(pricer)
                raw = position * float(capped.rate()) * geometry.notional * geometry.accrual
                native_raw[row, path] = raw
                native_deflated[row, path] = raw * ql.FlatForward(
                    ql.Date.from_date(today), discount_rate, ql.Actual365Fixed()).discount(
                        ql.Date.from_date(geometry.pay_date))
                index.clearFixings()
    finally:
        settings.evaluationDate = previous
        settings.enforcesTodaysHistoricFixings = enforce

    # Re-evaluate through the same public path mark function with a distinct
    # discount receipt; the first result above is the raw cashflow mark.
    assert dates[0] < dates[1] < fixing_dates[-1] <= dates[2] < geometry.pay_date == dates[3]
    np.testing.assert_allclose(marks, native_raw, rtol=2.e-4, atol=1.e-2)
    def discounted(currency_, amount, today, payment):
        assert currency_ == currency and payment == geometry.pay_date
        df = np.exp(-discount_rate * (payment - today).days / 365.)
        return np.asarray(amount) * df
    market.cashflow_mark = discounted
    deflated = price_overnight_optionlet_path_coupons(
        (optionlet,), dates, market, {index_name: resolver},
        {index_name: SimpleNamespace(index=index_name, day_counter=ql_index_type().dayCounter().name(),
            volatility_type="Normal", displacement=0., volatility_at_time=lambda *_: .15)})["ON-cap"]
    np.testing.assert_allclose(deflated, native_deflated, rtol=2.e-4, atol=1.e-2)


@pytest.mark.parametrize(("gearing", "spread"), [(1.2, 0.), (1., .001)])
def test_forward_overnight_optionlet_rejects_unsupported_gearing_and_spread(gearing, spread):
    from ingot.capfloor.overnight import forward_overnight_optionlet
    from ingot.errors import UnsupportedInputError

    contract = SimpleNamespace(index="USD-SOFR", coupon_day_count="Actual/360")
    row = SimpleNamespace(fixing_value=None, gearing=gearing, spread=spread)
    with pytest.raises(UnsupportedInputError, match="unit-geared zero-spread"):
        forward_overnight_optionlet(SimpleNamespace(asof=date(2024, 1, 2)), contract,
                                   row, None, None)


def test_overnight_capfloor_public_partition_entrypoint_prices_selected_sonia_surface(monkeypatch):
    from dataclasses import replace
    from ingot.adapters.product_inputs.exposure_capfloor_terms import (
        ExposureCapFloorPartition, ExposureOvernightCapFloorContract,
    )
    from ingot.adapters.scenario_inputs import exposure_capfloor_partition_marks as adapter

    marks, dates, _, _, _, _, geometry, optionlet, market, _, _ = (
        _overnight_optionlet_path_fixture(.15, "GBP-SONIA", "cap", 1.))
    asof = dates[0]
    index_ref = "Yield/GBP/GBP1D"
    vol_ref = "CapFloorVolatility/GBP/GBP_ON"
    selected = _selected_gbp_overnight_surface(asof)
    selected = replace(selected, optionlet_surface=SimpleNamespace(
        index="GBP-SONIA", day_counter="Actual/365 (Fixed)",
        volatility_type="Normal", displacement=0., volatility_at_time=lambda *_: .15))
    monkeypatch.setattr(adapter, "resolve_exposure_optionlets",
                        lambda *_: {"GBP-SONIA": selected})

    identity = SimpleNamespace(clock_reference_date=asof, path_ids=market.paths.path_ids,
                                base_currency="GBP")
    market.paths.identity = identity
    market.paths.model_spec_fingerprint = "native-on-path-fixture"
    market.projection_curves["GBP-SONIA"] = SimpleNamespace(
        reference=index_ref, currency="GBP", curve=market.projection_curves["GBP-SONIA"].curve)
    selector = SimpleNamespace(objects={
        "IndexForwardingCurves": SimpleNamespace(values={"GBP-SONIA": index_ref}),
        "CapFloorVolatilities": SimpleNamespace(values={"GBP": vol_ref}),
    })
    assembly = SimpleNamespace(asof=asof, source_sha256={"portfolioFile": "portfolio-hash"},
        roles={"pricing": SimpleNamespace(selector=selector),
               "simulation": SimpleNamespace(selector=selector)},
        assert_sources_unchanged=lambda: None)
    contract = ExposureOvernightCapFloorContract("ON-cap", "GBP", "GBP-SONIA", "1D",
                                                  (optionlet,))
    book = ExposureCapFloorPartition(((SimpleNamespace(trade_id="ON-cap", option_type="cap"),),),
                                     (contract,), {}, "portfolio-hash")
    run = SimpleNamespace(assembly=assembly,
        calibrated_run=SimpleNamespace(pricing_market=market))

    result = adapter.price_exposure_capfloor_partition(run, book)
    np.testing.assert_allclose(result["ON-cap"], marks, rtol=0., atol=0.)


def test_source_partition_compiles_overnight_cap_to_typed_daily_optionlet_geometry(tmp_path):
    from hashlib import sha256
    from pathlib import Path
    from ingot.adapters.product_inputs.exposure_capfloor_terms import (
        ExposureOvernightCapFloorContract, compile_exposure_capfloor_partition,
    )

    asof=date(2016,2,5)
    portfolio=ET.parse(Path(__file__).resolve().parents[3]/
        "fixtures/fast_validation/pythonore_ported/capfloor_collar/Input/portfolio_capfloor.xml")
    node=portfolio.getroot().find("Trade[@id='cap_01']")
    node.set("id","on-cap")
    node.findtext("TradeType")
    leg=node.find("./CapFloorData/LegData")
    leg.find("./FloatingLegData/Index").text="USD-SOFR"
    leg.find("./FloatingLegData/IsInArrears").text="true"
    leg.find("./FloatingLegData/FixingDays").text="0"
    rules=leg.find("./ScheduleData/Rules")
    rules.find("StartDate").text="20160208"
    rules.find("EndDate").text="20170208"
    rules.find("Tenor").text="1M"
    portfolio_file=tmp_path/"portfolio.xml"
    portfolio.write(portfolio_file)
    ore=tmp_path/"ore.xml"
    ore.write_text("""<ORE><Setup><Parameter name='useAtParCouponsCurves'>Y</Parameter>
      <Parameter name='useAtParCouponsTrades'>Y</Parameter><Parameter name='implyTodaysFixings'>Y</Parameter>
      </Setup></ORE>""")
    conventions=tmp_path/"conventions.xml"; conventions.write_text("<Conventions/>")
    engines=tmp_path/"engines.xml"
    engines.write_text("<PricingEngines><Product type='CapFloor'><Model>IborCapModel</Model>"
                       "<Engine>IborCapEngine</Engine></Product></PricingEngines>")
    fixings=tmp_path/"fixings.txt"; fixings.write_text("")
    asof_ql=ql.Date.from_date(asof)
    settings=ql.Settings.instance()
    previous_evaluation_date=settings.evaluationDate
    settings.evaluationDate=asof_ql
    curve=ql.FlatForward(asof_ql,.02,ql.Actual365Fixed())
    discount_ref="Yield/USD/USD1D"; projection_ref="Yield/USD/USDON"
    roles=SimpleNamespace(selector=SimpleNamespace(objects={
        "DiscountingCurves":SimpleNamespace(values={"USD":discount_ref}),
        "IndexForwardingCurves":SimpleNamespace(values={"USD-SOFR":projection_ref})}),
        discount_curves={"USD":curve},index_curves={"USD-SOFR":curve})
    files={"portfolioFile":portfolio_file,"conventionsFile":conventions,
           "pricingEnginesFile":engines,"fixingDataFile":fixings}
    hashes={"portfolioFile":sha256(portfolio_file.read_bytes()).hexdigest(),
            "conventionsFile":sha256(conventions.read_bytes()).hexdigest(),
            "oreXml":sha256(ore.read_bytes()).hexdigest()}
    assembly=SimpleNamespace(asof=asof,entrypoint=ore,product_types=("CapFloor",),
        source_files=files,source_sha256=hashes,roles={"pricing":roles},
        available_curves={discount_ref:curve,projection_ref:curve},
        assert_sources_unchanged=lambda:None)
    book=compile_exposure_capfloor_partition(assembly,("on-cap",))
    settings.evaluationDate=previous_evaluation_date
    assert isinstance(book.path_contracts[0],ExposureOvernightCapFloorContract)
    optionlet=book.path_contracts[0].optionlets[0]
    assert optionlet.option_type=="cap" and optionlet.coupon.index=="USD-SOFR"
    assert len(optionlet.coupon.fixing_dates)==len(optionlet.coupon.weights)


def test_overnight_capfloor_binds_raw_model_state_and_only_actual_source_observations():
    from ingot.adapters.scenario_inputs.exposure_capfloor_partition_marks import (
        _overnight_source_fixings, _validate_overnight_scenario_source,
    )
    from ingot.cashflows.native_path_book import OvernightOptionletPathCoupon, OvernightPathCoupon

    asof=date(2016,2,5)
    coupon=OvernightPathCoupon("on-cap",1,1,date(2016,3,1),date(2016,2,4),
        date(2016,2,10),.01,.01,"coupon",1_000_000.,True,"GBP","GBP-SONIA",0.,
        (date(2016,2,3),date(2016,2,4),date(2016,2,5),date(2016,2,8)),
        (date(2016,2,4),date(2016,2,5),date(2016,2,8),date(2016,2,9),date(2016,2,10)),
        (.002777777777777778,.002777777777777778,.008333333333333333,
         .002777777777777778))
    optionlet=OvernightOptionletPathCoupon(coupon,"cap",1.,.02)
    contract=SimpleNamespace(index_name="GBP-SONIA",currency="GBP",optionlets=(optionlet,))
    observed={("GBP-SONIA",date(2016,2,3)):.01,
              ("GBP-SONIA",date(2016,2,4)):.02,
              ("GBP-SONIA",date(2016,2,5)):.03,
              ("GBP-SONIA",date(2016,2,2)):.04}
    history=_overnight_source_fixings(SimpleNamespace(asof=asof),(contract,),observed)
    assert history=={date(2016,2,3):.01,date(2016,2,4):.02}
    with pytest.raises(UnsupportedInputError,match="missing required historical GBP-SONIA"):
        _overnight_source_fixings(SimpleNamespace(asof=asof),(contract,),
                                  {key:value for key,value in observed.items()
                                   if key[1]!=date(2016,2,4)})
    # ORE's source loader ignores a same-day fixing under this lane's
    # implyTodaysFixings policy; t0 therefore uses the scenario state.
    assert date(2016,2,5) not in history

    role_objects={
        "IndexForwardingCurves":SimpleNamespace(values={"GBP-SONIA":"Yield/GBP/GBP1D"}),
        "CapFloorVolatilities":SimpleNamespace(values={"GBP":"CapFloorVolatility/GBP/GBP_ON"}),
    }
    assembly=SimpleNamespace(asof=asof,roles={
        "pricing":SimpleNamespace(selector=SimpleNamespace(objects=role_objects)),
        "simulation":SimpleNamespace(selector=SimpleNamespace(objects=role_objects)),
    })
    dates=(asof,date(2016,2,10))
    market=SimpleNamespace(paths=SimpleNamespace(identity=SimpleNamespace(clock_reference_date=asof),
        grid=SimpleNamespace(calendar_dates=dates)),projection_curves={"GBP-SONIA":
            SimpleNamespace(reference="Yield/GBP/GBP1D",currency="GBP")})
    surface=_selected_gbp_overnight_surface(asof)
    _validate_overnight_scenario_source(assembly,market,contract,surface)
    market.projection_curves["GBP-SONIA"].reference="Yield/GBP/OTHER"
    with pytest.raises(UnsupportedInputError,match="not bound to the raw GBP-SONIA projection curve"):
        _validate_overnight_scenario_source(assembly,market,contract,surface)
    market.projection_curves["GBP-SONIA"].reference="Yield/GBP/GBP1D"
    market.paths.identity.clock_reference_date=date(2016,2,4)
    with pytest.raises(UnsupportedInputError,match="model state date differs"):
        _validate_overnight_scenario_source(assembly,market,contract,surface)


def test_overnight_capfloor_partition_entrypoint_passes_source_history_to_path_pricer(monkeypatch):
    from ingot.adapters.product_inputs.exposure_capfloor_terms import (
        ExposureCapFloorPartition, ExposureOvernightCapFloorContract,
    )
    from ingot.adapters.scenario_inputs import exposure_capfloor_partition_marks as adapter
    from ingot.cashflows.native_path_book import OvernightOptionletPathCoupon, OvernightPathCoupon

    asof=date(2016,2,5)
    coupon=OvernightPathCoupon("on-cap",1,1,date(2016,3,1),date(2016,2,4),
        date(2016,2,10),.01,.01,"coupon",1_000_000.,True,"GBP","GBP-SONIA",0.,
        (date(2016,2,3),date(2016,2,4),date(2016,2,5),date(2016,2,8)),
        (date(2016,2,4),date(2016,2,5),date(2016,2,8),date(2016,2,9),date(2016,2,10)),
        (.002777777777777778,.002777777777777778,.008333333333333333,
         .002777777777777778))
    optionlet=OvernightOptionletPathCoupon(coupon,"cap",1.,.02)
    contract=ExposureOvernightCapFloorContract("on-cap","GBP","GBP-SONIA","1M",(optionlet,))
    components=((SimpleNamespace(trade_id="on-cap",option_type="cap"),),)
    observed={("GBP-SONIA",date(2016,2,3)):.01,("GBP-SONIA",date(2016,2,4)):.02,
              ("GBP-SONIA",asof):.03,("GBP-SONIA",date(2016,2,2)):.04}
    book=ExposureCapFloorPartition(components,(contract,),observed,"portfolio-hash")
    dates=(asof,date(2016,2,10))
    identity=SimpleNamespace(clock_reference_date=asof,path_ids=(0,1),base_currency="GBP")
    paths=SimpleNamespace(identity=identity,grid=SimpleNamespace(calendar_dates=dates),
        path_ids=(0,1),model_spec_fingerprint="model-spec")
    binding=SimpleNamespace(reference="Yield/GBP/GBP1D",currency="GBP")
    market=SimpleNamespace(paths=paths,projection_curves={"GBP-SONIA":binding})
    selector=SimpleNamespace(objects={
        "IndexForwardingCurves":SimpleNamespace(values={"GBP-SONIA":"Yield/GBP/GBP1D"}),
        "CapFloorVolatilities":SimpleNamespace(values={"GBP":"CapFloorVolatility/GBP/GBP_ON"}),
    })
    assembly=SimpleNamespace(asof=asof,source_sha256={"portfolioFile":"portfolio-hash"},
        roles={"pricing":SimpleNamespace(selector=selector),
               "simulation":SimpleNamespace(selector=selector)},
        assert_sources_unchanged=lambda:None)
    run=SimpleNamespace(assembly=assembly,
        calibrated_run=SimpleNamespace(pricing_market=market))
    surface=_selected_gbp_overnight_surface(asof)
    monkeypatch.setattr(adapter,"resolve_exposure_optionlets",
        lambda _assembly,_contracts:{"GBP-SONIA":surface})
    seen={}
    def price(optionlets,valuation_dates,scenario_market,fixings_by_index,surfaces_by_index):
        seen["optionlets"]=optionlets
        seen["dates"]=valuation_dates
        seen["surface"]=surfaces_by_index["GBP-SONIA"]
        seen["history"]=fixings_by_index["GBP-SONIA"].history
        assert scenario_market is market
        return {"on-cap":np.ones((len(dates),len(paths.path_ids)))}
    monkeypatch.setattr(adapter,"price_overnight_optionlet_path_coupons",price)
    result=adapter.price_exposure_capfloor_partition(run,book)
    assert seen["history"]=={date(2016,2,3):.01,date(2016,2,4):.02}
    assert tuple(seen["optionlets"])==(optionlet,) and seen["dates"]==dates
    assert seen["surface"] is surface.optionlet_surface
    assert result["on-cap"].shape==(len(dates),len(paths.path_ids))


@pytest.mark.parametrize("simulate,decay",[("true","ConstantVariance"),("false","ForwardVariance")])
def test_mixed_optionlet_source_rejects_unsupported_simulation_decay(tmp_path,simulate,decay):
    role=SimpleNamespace(selector=SimpleNamespace(objects={}))
    simulation=tmp_path/"simulation.xml"
    simulation.write_text(f"<Simulation><Market><CapFloorVolatilities><Simulate>{simulate}</Simulate>"
                          f"<ReactionToTimeDecay>{decay}</ReactionToTimeDecay></CapFloorVolatilities></Market></Simulation>")
    config=tmp_path/"curve.xml";config.write_text("<CurveConfiguration/>")
    ore=tmp_path/"source.xml";ore.write_text("<ORE><Setup/></ORE>")
    source=SimpleNamespace(assert_sources_unchanged=lambda:None,entrypoint=ore,
        roles={"pricing":role,"simulation":role},source_files={"simulationFile":simulation,"curveConfigFile":config})
    with pytest.raises((ValueError,UnsupportedInputError),match="[Ss]imulat|ConstantVariance"):
        resolve_exposure_optionlets(source,())


@pytest.mark.parametrize("setup,override,error", [
    ('<Parameter name="useAtParCouponsCurves">N</Parameter>', "", "useAtParCouponsCurves=N"),
    ('<Parameter name="useAtParCouponsTrades">N</Parameter>', "", "useAtParCouponsTrades=N"),
    ("", "<IborIndex><Id>GBP-LIBOR-6M</Id></IborIndex>", "explicit IborIndex overrides"),
    ("", "<OvernightIndex><Id>GBP-SONIA</Id></OvernightIndex>", "explicit OvernightIndex overrides"),
])
def test_mixed_capfloor_and_irs_guard_precedes_compilation_and_calibration(tmp_path, monkeypatch, setup, override, error):
    from hashlib import sha256
    from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_exposure_capfloor_partition
    from ingot.adapters.scenario_inputs import exposure_linear_calibrated as linear
    ore = tmp_path / "ore.xml"
    conventions = tmp_path / "conventions.xml"
    ore.write_text(f"<ORE><Setup>{setup}</Setup></ORE>")
    conventions.write_text(f"<Conventions>{override}</Conventions>")
    assembly = SimpleNamespace(entrypoint=ore, source_files={"conventionsFile": conventions},
        source_sha256={"oreXml": sha256(ore.read_bytes()).hexdigest(),
                       "conventionsFile": sha256(conventions.read_bytes()).hexdigest()},
        product_types=("CapFloor", "Swap"), assert_sources_unchanged=lambda: None)
    monkeypatch.setattr(linear, "assemble_exposure_market", lambda *a, **k: assembly)
    monkeypatch.setattr(linear, "build_exposure_ccs_calibration_market",
                        lambda *a, **k: pytest.fail("unsupported source reached calibration"))
    with pytest.raises(UnsupportedInputError, match=error):
        compile_exposure_capfloor_partition(assembly, ("cap",))
    with pytest.raises(UnsupportedInputError, match=error):
        linear.build_exposure_linear_calibrated_run(ore)


def test_asof_fixing_policy_distinguishes_loaded_t0_and_scenario_backfill():
    import numpy as np
    from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings

    asof, update = date(2016, 2, 5), date(2016, 5, 6)
    prior = date(2016, 2, 4)
    name = "USD-LIBOR-3M"
    forecasts = {asof: np.array([.007, .007]), update: np.array([.02, .03])}
    market = SimpleNamespace(projection_curves={name:SimpleNamespace(currency="USD")},
        paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=(asof,update,date(2016,8,5))),path_ids=(0,1)),
        forward_rate=lambda name,today,*args:forecasts[today])
    index = ql.USDLibor(ql.Period("3M"))
    history = {prior: .012, asof: .04}
    native = LgmIndexFixings(market,name,index,history,asof_update_policy="scenario_backfill")
    frozen = LgmIndexFixings(market,name,index,history)
    period = (date(2016,2,9),date(2016,5,9),.25)
    np.testing.assert_array_equal(native.rate(asof,asof,*period), [.04,.04])
    np.testing.assert_array_equal(native.rate(update,asof,*period), [.02,.03])
    np.testing.assert_array_equal(native.rate(update,prior,*period), [.012,.012])
    np.testing.assert_array_equal(frozen.rate(update,asof,*period), [.04,.04])
    absent = LgmIndexFixings(market,name,index,{prior:.012},asof_update_policy="scenario_backfill")
    np.testing.assert_array_equal(absent.rate(asof,asof,*period), [.007,.007])
    np.testing.assert_array_equal(absent.rate(update,asof,*period), [.02,.03])
    with pytest.raises(ValueError, match="unsupported as-of fixing update policy"):
        LgmIndexFixings(market,name,index,history,asof_update_policy="invented")


@pytest.mark.parametrize("flag,include_today", [("Y",False),("N",True),("true",False),("false",True)])
def test_mixed_source_loader_filters_todays_fixings_according_to_config(tmp_path,flag,include_today):
    from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
    ore=tmp_path/"ore.xml"
    ore.write_text(f'<ORE><Setup><Parameter name="implyTodaysFixings">{flag}</Parameter></Setup></ORE>')
    fix=tmp_path/"fixings.txt"
    fix.write_text("2016-02-04 USD-LIBOR-3M .007\n2016-02-05 USD-LIBOR-3M .04\n2016-02-08 USD-LIBOR-3M .08\n")
    asof=date(2016,2,5)
    assembly=SimpleNamespace(asof=asof,entrypoint=ore,source_files={"fixingDataFile":fix},
                             assert_sources_unchanged=lambda:None)
    expected={("USD-LIBOR-3M",date(2016,2,4)):.007}
    if include_today:
        with pytest.raises(UnsupportedInputError,match="fixing-aware calibration"):
            load_exposure_fixings(assembly)
        # N remains valid without an observed as-of fixing.
        fix.write_text("2016-02-04 USD-LIBOR-3M .007\n")
    assert load_exposure_fixings(assembly)==expected
    ore.write_text('<ORE><Setup><Parameter name="fixingCutOffDate">2016-02-08</Parameter></Setup></ORE>')
    with pytest.raises(UnsupportedInputError,match="fixing cutoff"):
        load_exposure_fixings(assembly)


def test_source_collar_components_retain_shared_terms_and_distinct_strike_roles():
    from pathlib import Path
    from ingot.adapters.ore_trade_input import _parse_capfloor, _parse_capfloor_components

    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "fast_validation/pythonore_ported/capfloor_collar/Input/portfolio_capfloor.xml"
    leg = ET.parse(fixture).getroot().find("Trade")
    # Coincident numeric strikes still have distinct call/put identities.
    cap = leg.find("./CapFloorData/Caps/Cap")
    floor = ET.SubElement(leg.find("./CapFloorData/Floors"), "Floor")
    floor.text = cap.text
    args = (leg, "collar", "CP", "NS")
    components = _parse_capfloor_components(*args)
    assert [item.option_type for item in components] == ["cap", "floor"]
    assert all(item.trade_id == "collar" and item.position == -1
               and item.strike == float(cap.text) for item in components)
    assert len({(item.notional, item.index, item.start, item.end, item.fixing_days)
                for item in components}) == 1
    with pytest.raises(UnsupportedInputError, match="exactly one"):
        _parse_capfloor(*args)  # narrower standalone raw request remains fail-closed
    floor.set("startDate", "20160209")
    with pytest.raises(UnsupportedInputError, match="undated scalar"):
        _parse_capfloor_components(*args)
    floor.attrib.clear()
    ET.SubElement(leg.find("./CapFloorData/Floors"), "Floor").text = "0.01"
    with pytest.raises(UnsupportedInputError, match="at most one scalar"):
        _parse_capfloor_components(*args)
