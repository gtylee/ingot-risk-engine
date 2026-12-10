"""Native cap/floor quote recipes checked independently with QuantLib cashflows."""
from dataclasses import replace
from datetime import date
from math import exp, sqrt
from pathlib import Path
from shutil import copytree

import QuantLib as ql
from QuantLib.QuantLib import _MakeCapFloor
import pytest

from ingot.capfloor.native_calibration import (
    CapFloorVolQuote, CapFloorVolRecipe, CapFloorInterpolation,
    calibrate_capfloor, native_overnight_optionlet_diagnostic,
)
from ingot.capfloor.contracts import CapFloorContract, CapFloorOptionlet
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.helper_ql_state import source_curve_ql_state

ASOF=date(2016,2,5)


def market_curve(curve_id,rate,currency="EUR",asof=ASOF):
    maturity=date(2036,2,5)
    return DatedCurve(curve_id,currency,((asof,1.),(maturity,exp(-rate*(maturity-asof).days/365.))))


def curves(currency="EUR",asof=ASOF):
    return {key:market_curve(key,value,currency,asof)
            for key,value in (("pricing",.017),("projection",.028),("stripping",.021))}


def recipe(**changes):
    args=dict(surface_id="native-caps",index="EUR-EURIBOR-6M",
        quote_kind="TermVolatilities",input_model="Normal",output_model="Normal",
        input_displacement=0.,output_displacement=0.,pricing_discount_id="pricing",
        projection_id="projection",stripping_discount_id="stripping",calendar="TARGET",
        day_count="ACT/365F",settlement_days=0,interpolation="LinearFlat",
        rate_computation_period=None,at_par_coupons=True)
    inputs={**args,**changes}
    quotes=inputs.pop("quotes",None)
    if quotes is not None:
        return CapFloorVolRecipe(quotes=quotes,**inputs)
    return CapFloorVolRecipe.from_grid(expiries=("1Y","2Y","3Y"),strikes=(.02,.03),
        volatilities=((.007,.0075),(.008,.0085),(.009,.0095)),
        quote_ids=(("one-a","one-b"),("two-a","two-b"),("three-a","three-b")),**inputs)


def qcurve(curve):
    dates=[ql.Date.from_date(d) for d,_ in curve.knots]
    counter=ql.Actual360() if curve.day_count=="A360" else ql.Actual365Fixed()
    result=ql.DiscountCurve(dates,[v for _,v in curve.knots],counter)
    if curve.extrapolate:
        result.enableExtrapolation()
    return result


def independent_helper(index,expiry,strike,kind):
    maker=_MakeCapFloor(kind,ql.Period(expiry),index,strike)
    maker.withEffectiveDate(index.valueDate(ql.Date.from_date(ASOF)),True)
    maker.withCalendar(ql.TARGET())
    maker.withEndOfMonth(False)
    return maker.makeCapFloor()


def assert_independent_premiums(calibration,sources):
    surface=calibration.surface
    spec=calibration.recipe
    q_asof=ql.Date.from_date(ASOF)
    discount=qcurve(sources["stripping"])
    projection=qcurve(sources["projection"])
    with source_curve_ql_state(ASOF,at_par_coupons=spec.at_par_coupons):
        index=ql.Euribor6M(ql.YieldTermStructureHandle(projection))
        handle=ql.YieldTermStructureHandle(discount)
        for receipt in calibration.quote_receipts:
            strike=receipt.strike
            base=independent_helper(index,receipt.expiry,strike,ql.CapFloor.Cap)
            kind=ql.CapFloor.Floor if base.atmRate(discount)>strike else ql.CapFloor.Cap
            helper=independent_helper(index,receipt.expiry,strike,kind)
            model=ql.Normal if spec.input_model=="Normal" else ql.ShiftedLognormal
            flat=ql.ConstantOptionletVolatility(q_asof,ql.TARGET(),ql.Following,
                receipt.quoted_volatility,ql.Actual365Fixed(),model,spec.input_displacement)
            vol_handle=ql.OptionletVolatilityStructureHandle(flat)
            engine=(ql.BachelierCapFloorEngine(handle,vol_handle) if spec.input_model=="Normal"
                    else ql.BlackCapFloorEngine(handle,vol_handle,spec.input_displacement))
            helper.setPricingEngine(engine)
            assert receipt.target_unit_premium==pytest.approx(helper.NPV(),abs=2e-14)
            coupons=[ql.as_floating_rate_coupon(cf) for cf in helper.floatingLeg()]
            assert receipt.fixing_dates==tuple(c.fixingDate().to_date() for c in coupons)
            option=ql.Option.Call if kind==ql.CapFloor.Cap else ql.Option.Put
            repriced=0.
            for coupon in coupons:
                date_=coupon.fixingDate()
                t=ql.Actual365Fixed().yearFraction(q_asof,date_)
                vol=surface.volatility(date_.to_date(),strike)
                stddev=vol*sqrt(t)
                fwd=coupon.indexFixing()
                premium=(ql.bachelierBlackFormula(option,strike,fwd,stddev)
                    if spec.output_model=="Normal" else
                    ql.blackFormula(option,strike,fwd,stddev,1.,spec.output_displacement))
                repriced+=coupon.nominal()*coupon.accrualPeriod()*discount.discount(coupon.date())*premium
            assert receipt.fitted_unit_premium==pytest.approx(repriced,abs=2e-14)
            assert receipt.premium_residual==pytest.approx(0.,abs=1e-8)


@pytest.mark.parametrize("output,shift",[("Normal",0.),("Lognormal",0.),("ShiftedLognormal",.02)])
def test_native_linear_term_premium_receipts_and_explicit_output_model(output,shift):
    src=curves()
    spec=recipe(output_model=output,output_displacement=shift)
    calibration=calibrate_capfloor(asof=ASOF,recipe=spec,curves=src)
    assert calibration.surface.volatility_type==output
    assert calibration.surface.displacement==shift
    assert calibration.dependency_ids==("pricing","projection","stripping")
    assert tuple(b.role for b in calibration.curve_bindings)==("pricing_discount","projection","stripping_discount")
    assert tuple(b.source_identity for b in calibration.curve_bindings)==tuple(
        src[key].resolve(ASOF).source_identity for key in calibration.dependency_ids)
    assert tuple(r.quote_id for r in calibration.quote_receipts)==(
        "one-a","one-b","two-a","two-b","three-a","three-b")
    assert calibration.max_abs_premium_residual<1e-8
    assert_independent_premiums(calibration,src)


def test_native_shifted_input_to_normal_and_pricing_strip_roles_are_distinct():
    src=curves()
    spec0=recipe()
    q=tuple(replace(v,volatility=v.volatility*25.) for v in spec0.quotes)
    spec=recipe(quotes=q,input_model="ShiftedLognormal",input_displacement=.02)
    base=calibrate_capfloor(asof=ASOF,recipe=spec,curves=src)
    assert_independent_premiums(base,src)
    other_pricing=src|{"pricing":market_curve("pricing",.05)}
    result=calibrate_capfloor(asof=ASOF,recipe=spec,curves=other_pricing)
    assert result.surface.volatilities==base.surface.volatilities
    assert result.source_identity!=base.source_identity
    other_strip=src|{"stripping":market_curve("stripping",.05)}
    result=calibrate_capfloor(asof=ASOF,recipe=spec,curves=other_strip)
    assert result.surface.volatilities!=base.surface.volatilities
    assert_independent_premiums(result,other_strip)
    shuffled=calibrate_capfloor(asof=ASOF,recipe=replace(spec,quotes=tuple(reversed(q))),curves=src)
    assert shuffled.source_identity==base.source_identity
    assert shuffled.surface.volatilities==base.surface.volatilities


def test_native_cubic_term_grid_reprices_original_native_helper_premiums():
    src=curves()
    spec=recipe(interpolation="CubicTerm")
    result=calibrate_capfloor(asof=ASOF,recipe=spec,curves=src)
    assert result.max_abs_premium_residual<1e-8
    assert_independent_premiums(result,src)


def test_direct_optionlet_nodes_are_quoted_not_invented_term_premiums():
    spec=recipe(quote_kind="OptionletVolatilities",input_model="ShiftedLognormal",
                output_model="ShiftedLognormal",input_displacement=.02,output_displacement=.02,
                interpolation=CapFloorInterpolation(time="Linear",strike="LinearFlat"))
    result=calibrate_capfloor(asof=ASOF,recipe=spec,curves=curves())
    assert result.surface.volatilities==spec.grid.volatilities
    assert result.max_abs_premium_residual is None
    for row in result.quote_receipts:
        assert row.target_unit_premium is row.fitted_unit_premium is None
        assert row.direct_residual==pytest.approx(0.,abs=1e-14)
        assert result.surface.source_quote_ids(row.fixing_dates[0],row.strike)==(row.quote_id,)


def test_native_direct_overnight_asof_clock_and_actual_shared_coupon_diagnostic():
    asof=ASOF
    sources=curves("GBP")
    spec=recipe(index="GBP-SONIA",quote_kind="OptionletVolatilities",calendar="UK",
                rate_computation_period="6M",settlement_days=2)
    result=calibrate_capfloor(asof=asof,recipe=spec,curves=sources)
    qasof=ql.Date.from_date(asof)
    discount=qcurve(sources["pricing"])
    projection=qcurve(sources["projection"])
    with source_curve_ql_state(asof,at_par_coupons=True):
        index=ql.Sonia(ql.YieldTermStructureHandle(projection))
        calendar=index.fixingCalendar()
        start=calendar.advance(calendar.adjust(qasof),2,ql.Days)
        expected=[]
        schedules=[]
        for expiry in spec.grid.expiries:
            end=calendar.adjust(start+ql.Period(expiry),ql.ModifiedFollowing)
            schedule=ql.Schedule(start,end,ql.Period("6M"),calendar,ql.ModifiedFollowing,
                ql.ModifiedFollowing,ql.DateGeneration.Backward,False)
            coupon=ql.OvernightIndexedCoupon(schedule[-1],1.,schedule[-2],schedule[-1],
                                              index,1.,0.,dayCounter=ql.Actual365Fixed())
            expected.append(coupon.fixingDates()[0].to_date())
            schedules.append((schedule[-2],schedule[-1]))
        assert result.fixing_dates==tuple(expected)
        assert result.surface.fixing_times==pytest.approx(tuple(
            (value-asof).days/365. for value in expected),abs=1e-15)
        assert all(row.direct_residual==pytest.approx(0.,abs=1e-14) for row in result.quote_receipts)
        start,end=schedules[0]
        nominal,strike=1e6,.025
        native=ql.OvernightIndexedCoupon(end,nominal,start,end,index,1.,0.,dayCounter=ql.Actual365Fixed())
        fixes=native.fixingDates()
        tau=native.accrualPeriod()
        row=CapFloorOptionlet(first_fixing_date=fixes[0].to_date(),fixing_date=fixes[-1].to_date(),
            pay_date=end.to_date(),coupon_start=start.to_date(),coupon_end=end.to_date(),
            index_accrual=tau,coupon_accrual=tau,notional=nominal,strike=strike,
            gearing=1.,spread=0.,fixing_value=None,quote_ids=())
        contract=CapFloorContract(trade_id="native-sonia-caplet",currency="GBP",index="GBP-SONIA",
            option_type="cap",position=1.,optionlets=(row,),index_day_count="ACT/365F",
            coupon_day_count="ACT/365F",index_period="1D",index_override=None,
            fixing_days=index.fixingDays())
        diag=native_overnight_optionlet_diagnostic(calibration=result,curves=sources,
                                                   contract=contract,optionlet=row)
        handle=ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
            qasof,calendar,ql.Following,diag.quote_volatility,ql.Actual365Fixed(),ql.Normal,0.))
        capped=ql.CappedFlooredOvernightIndexedCoupon(native,strike,ql.nullDouble(),True,False)
        capped.setPricer(ql.BlackCompoundingOvernightIndexedCouponPricer(handle,False))
        assert diag.forward_rate==pytest.approx(native.rate(),abs=2e-14)
        assert diag.option_rate==pytest.approx(capped.rate(),abs=2e-14)
        assert diag.effective_volatility==pytest.approx(capped.effectiveCapletVolatility(),abs=2e-14)
        assert diag.signed_pv==pytest.approx(capped.rate()*nominal*tau*discount.discount(end),abs=1e-8)
    with pytest.raises(ValueError,match="dependency identities"):
        native_overnight_optionlet_diagnostic(calibration=result,
            curves=sources|{"pricing":market_curve("pricing",.09,"GBP")},
            contract=contract,optionlet=row)


def test_native_validation_fails_closed_before_calibration():
    spec=recipe()
    with pytest.raises(ValueError,match="quote IDs"):
        replace(spec,quotes=spec.quotes+(replace(spec.quotes[0],expiry="4Y"),))
    with pytest.raises(ValueError,match="equivalent"):
        replace(spec,quotes=spec.quotes+(replace(spec.quotes[0],quote_id="other",expiry="12M"),))
    with pytest.raises(UnsupportedInputError,match="rectangular"):
        replace(spec,quotes=spec.quotes[:-1])
    with pytest.raises(ValueError,match="displacement"):
        replace(spec,output_displacement=.02)
    with pytest.raises(UnsupportedInputError,match="identical"):
        replace(spec,quote_kind="OptionletVolatilities",output_model="Lognormal")
    with pytest.raises(UnsupportedInputError,match="overnight"):
        replace(spec,index="GBP-SONIA",rate_computation_period="6M")
    with pytest.raises(UnsupportedInputError,match="zero settlement"):
        replace(spec,settlement_days=2)
    with pytest.raises(UnsupportedInputError,match="materialized DatedCurve"):
        calibrate_capfloor(asof=ASOF,recipe=spec,curves={"pricing":curves()["pricing"]})
    with pytest.raises(ValueError,match="incorrect curve identity"):
        calibrate_capfloor(asof=ASOF,recipe=spec,curves=curves()|{"pricing":curves()["projection"]})
    with pytest.raises(ValueError,match="incorrect curve identity/currency"):
        calibrate_capfloor(asof=ASOF,recipe=spec,curves=curves("GBP"))


def test_native_normal_negative_forward_and_direct_nonfuture_overnight_rejected():
    src=curves()|{"projection":market_curve("projection",-.003)}
    spec0=recipe()
    quotes=tuple(replace(q,strike=q.strike-.028) for q in spec0.quotes)
    spec=replace(spec0,quotes=quotes)
    calibrated=calibrate_capfloor(asof=ASOF,recipe=spec,curves=src)
    assert calibrated.max_abs_premium_residual<1e-8
    assert_independent_premiums(calibrated,src)
    direct=recipe(index="GBP-SONIA",quote_kind="OptionletVolatilities",calendar="UK",
                  rate_computation_period="6M",settlement_days=0,
                  quotes=(CapFloorVolQuote(quote_id="on-started",expiry="6M",strike=.02,volatility=.007),))
    with pytest.raises(UnsupportedInputError,match="wholly future"):
        calibrate_capfloor(asof=ASOF,recipe=direct,curves=curves("GBP"))


def test_native_term_recipe_matches_notebook16_raw_source_fixture_and_independent_ql(tmp_path):
    """Same lossless date nodes and raw vol quotes as notebook 16's first cap case."""
    from ingot.adapters.ore_capfloor_vol import capfloor_calibration_specs
    from ingot.adapters.ore_input import read_request
    from ingot.adapters.ore_market_build import build_source_bound_market
    from ingot.adapters.ore_market_snapshot import load_market_snapshot
    from ingot.capfloor import build_optionlet_market

    fixture=Path(__file__).parents[1]/"fixtures/eur_cap_floor/Input"
    copytree(fixture,tmp_path/"Input")
    request=read_request(tmp_path/"Input/ore.xml")
    snapshot=load_market_snapshot(request)
    market=build_source_bound_market(request,snapshot)
    spec=capfloor_calibration_specs(request)["EUR-EURIBOR-6M"]
    source=build_optionlet_market(snapshot,market,spec).surface(spec.index)

    def transport(key, handle):
        assert isinstance(handle,ql.DiscountCurve)
        return DatedCurve(key,"EUR",tuple((d.to_date(),df) for d,df in handle.nodes()),
            day_count="A360",extrapolate=handle.allowsExtrapolation())

    # These transports are exact for the source's selected log-linear
    # discount-node curves; native calibration consumes no XML objects.
    native_curves={
        "pricing":transport("pricing",market.discount_curves["EUR"]),
        "projection":transport("projection",market.forwarding_curves[spec.index]),
        "stripping":transport("stripping",market.capfloor_stripping_curves[spec.index]),
    }
    native_quotes=tuple(
        CapFloorVolQuote(quote_id=quote_id,expiry=expiry,strike=strike,
            volatility=snapshot.quote_values[quote_id])
        for expiry,row in zip(("1Y","2Y","5Y"),source.term_quote_ids)
        for strike,quote_id in row
    )
    native_spec=recipe(quotes=native_quotes,interpolation="Linear",
        allow_extrapolation=True)
    result=calibrate_capfloor(asof=snapshot.asof,recipe=native_spec,curves=native_curves)
    assert result.surface.fixing_dates==source.fixing_dates
    assert result.surface.fixing_times==source.fixing_times
    assert result.surface.volatilities==source.volatilities
    assert result.surface.term_quote_ids==source.term_quote_ids
    assert len(result.quote_receipts)==9
    assert_independent_premiums(result,native_curves)

@pytest.mark.parametrize("model,shift,strike", [
    ("Lognormal",0.,-.01),("ShiftedLognormal",.02,-.03),
])
def test_native_direct_black_rejects_negative_shifted_strike(model,shift,strike):
    with pytest.raises(ValueError,match="nonnegative shifted strike"):
        recipe(quote_kind="OptionletVolatilities",input_model=model,output_model=model,
               input_displacement=shift,output_displacement=shift,
               quotes=(CapFloorVolQuote(quote_id="bad",expiry="1Y",strike=strike,volatility=.007),))


def test_native_started_overnight_optionlet_uses_exact_daily_fixings_and_restores_history():
    sources = curves("GBP")
    spec = recipe(index="GBP-SONIA", quote_kind="OptionletVolatilities", calendar="UK",
                  settlement_days=2, rate_computation_period="6M", allow_extrapolation=True)
    calibrated = calibrate_capfloor(asof=ASOF, recipe=spec, curves=sources)
    start, end = date(2016, 2, 1), date(2016, 8, 1)
    last_fixing = date(2016, 7, 29)
    tau = (end - start).days / 365
    row = CapFloorOptionlet(first_fixing_date=start, fixing_date=last_fixing,
                          pay_date=end, coupon_start=start, coupon_end=end,
                          index_accrual=tau, coupon_accrual=tau,
                          notional=1e6, strike=.025)
    contract = CapFloorContract(trade_id="started-sonia", currency="GBP", index="GBP-SONIA",
                                option_type="cap", position=1., optionlets=(row,),
                                index_day_count="ACT/365F", coupon_day_count="ACT/365F",
                                index_period="1D", fixing_days=0)
    histories = {date(2016, 2, i): fixing for i, fixing in
                 enumerate((.04, .03, .025, .018), start=1)}
    assert calibrated.surface.calibration_input_quote_ids == tuple(q.quote_id for q in spec.quotes)
    qasof = ql.Date.from_date(ASOF)
    # Independent ORE QuantExt global pricer formula: compound the realised
    # daily fixings, then telescope all future observations.
    from math import prod
    historical_growth = prod(1 + rate/365 for rate in histories.values())
    growth = historical_growth / qcurve(sources["projection"]).discount(ql.Date.from_date(end))
    forward = (growth - 1) / tau
    t0, t1 = ((d - ASOF).days / 365 for d in (start, last_fixing))
    sigma = calibrated.surface.volatility(date(2016, 2, 6), .025)
    stddev = sigma * sqrt(t1**3 / (t1 - t0)**2 / 3)
    expected = 1e6 * tau * qcurve(sources["pricing"]).discount(ql.Date.from_date(end)) * ql.bachelierBlackFormula(
        ql.Option.Call, .025, forward, stddev)
    # Polluted ambient history must not fill a missing contractual source
    # observation, and it must be restored whether valuation succeeds or fails.
    index = ql.Sonia()
    original = index.timeSeries()
    saved = tuple(zip(original.dates(), original.values()))
    today = ql.Settings.instance().enforcesTodaysHistoricFixings
    try:
        index.clearFixings()
        index.addFixing(ql.Date.from_date(start), .99)
        ql.Settings.instance().enforcesTodaysHistoricFixings = True
        with pytest.raises(UnsupportedInputError, match="missing historical fixing"):
            native_overnight_optionlet_diagnostic(calibration=calibrated, curves=sources,
                contract=contract, optionlet=row, historical_fixings={})
        assert index.timeSeries()[ql.Date.from_date(start)] == .99
        assert ql.Settings.instance().enforcesTodaysHistoricFixings
        value = native_overnight_optionlet_diagnostic(calibration=calibrated, curves=sources,
            contract=contract, optionlet=row, historical_fixings=histories)
        assert value.forward_rate == pytest.approx(forward, abs=2e-14)
        assert value.quote_volatility == sigma
        assert value.effective_volatility == pytest.approx(stddev / sqrt(t1), abs=2e-14)
        assert value.signed_pv == pytest.approx(expected, abs=2e-8)
        assert index.timeSeries()[ql.Date.from_date(start)] == .99
        assert ql.Settings.instance().enforcesTodaysHistoricFixings
        # A fully fixed coupon whose last fixing is yesterday is now an
        # intrinsic payoff, not a request for historical volatility.
        fixed_end = date(2016, 2, 5)
        fixed = replace(
            row, fixing_date=date(2016, 2, 4), coupon_end=fixed_end,
            pay_date=date(2016, 2, 8), index_accrual=4 / 365, coupon_accrual=4 / 365)
        fixed_contract = replace(contract, optionlets=(fixed,))
        fixed_value = native_overnight_optionlet_diagnostic(calibration=calibrated, curves=sources,
            contract=fixed_contract, optionlet=fixed, historical_fixings=histories)
        assert fixed_value.quote_volatility == fixed_value.effective_volatility == 0
        assert fixed_value.forward_rate == pytest.approx((historical_growth-1)/(4/365), abs=2e-14)
        assert fixed_value.option_rate == pytest.approx(max(fixed_value.forward_rate-.025, 0.))
    finally:
        index.clearFixings()
        if saved:
            index.addFixings([day for day, _ in saved], [v for _, v in saved])
        ql.Settings.instance().enforcesTodaysHistoricFixings = today
