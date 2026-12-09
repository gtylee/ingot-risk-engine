"""Independent native QL and pinned ORE C++ calibration evidence."""
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from math import exp

import QuantLib as ql
import pytest

from ingot.market.native_inputs import DatedCurve
from ingot.market.native_secondary_calibration import (
    FlatCurve, DiscountRatioRecipe, BmaRatioRecipe, NativeBmaRatioQuote,
    NativeBmaPaymentTerms, build_native_secondary_curve, secondary_dependencies,
)


ASOF = date(2016, 2, 5)


def _flat(identity, currency, rate, *, anchor=ASOF, clock="ACT/365F", extrapolate=True):
    return FlatCurve(
        curve_id=identity, currency=currency, rate=rate,
        anchor_date=anchor, end_date=anchor+timedelta(days=1826),
        day_count=clock, extrapolate=extrapolate, provenance="independent flat quote")


def _dated(identity, currency, offsets, values, *, anchor=ASOF, clock="A365F", extrapolate=True):
    return DatedCurve(
        curve_id=identity,currency=currency, knots=tuple(
            (anchor+timedelta(days=days),df) for days,df in zip(offsets,values)),
        day_count=clock, extrapolate=extrapolate, provenance="independent explicit knots")


@pytest.mark.parametrize("clock",["ACT/365F","ACT/360","ACT/ACT"])
def test_flat_exact_rate_and_immutable_receipt(clock):
    recipe = _flat("flat","GBP",-.0123,clock=clock,extrapolate=False)
    dated, receipt = build_native_secondary_curve(asof=ASOF,recipe=recipe,dependencies={})
    independent_dc = {"ACT/365F":ql.Actual365Fixed(),"ACT/360":ql.Actual360(),
                      "ACT/ACT":ql.ActualActual(ql.ActualActual.ISDA)}[clock]
    oracle=ql.FlatForward(ql.Date.from_date(ASOF),-.0123,independent_dc)
    coordinates=(0.,.5,1.2345,date(2018,3,8),recipe.end_date)
    expected=tuple(oracle.discount(ql.Date.from_date(x) if type(x) is date else x) for x in coordinates)
    assert receipt.view.discounts_at(coordinates)==pytest.approx(expected,abs=2e-15)
    assert receipt.view.anchor_date==ASOF and receipt.view.end_date==recipe.end_date
    assert not receipt.pillars and not receipt.dependency_identities
    assert receipt.dependency_identity is None
    assert (dated is not None)==(clock!="ACT/ACT")
    assert (receipt.transport_reason is None)==(dated is not None)
    if dated is not None:
        assert receipt.source_identity==dated.resolve(ASOF).source_identity
    with pytest.raises(FrozenInstanceError):
        receipt.view.anchor_date=date(2000,1,1)
    with pytest.raises(TypeError):
        receipt.view.knots[0]=(ASOF,.99)
    with pytest.raises((ValueError,RuntimeError)):
        receipt.view.discount(recipe.end_date+timedelta(days=30))
    for invalid in (False, -1.,float("nan"), ASOF-timedelta(days=1)):
        with pytest.raises(ValueError):
            receipt.view.discount(invalid)


def _native(curve):
    ql_dc=ql.Actual360() if curve.day_count=="A360" else ql.Actual365Fixed()
    result=ql.DiscountCurve([ql.Date.from_date(d) for d,_ in curve.knots],
                            [v for _,v in curve.knots],ql_dc)
    if curve.extrapolate:
        result.enableExtrapolation()
    return result


def _ratio(**changes):
    return DiscountRatioRecipe(**(dict(
        curve_id="AUD-collateralized-EUR",currency="AUD",base_curve_id="eur-collateral",
        numerator_curve_id="aud-common-collateral",denominator_curve_id="eur-common-collateral",
        provenance="ORE cross-currency collateral ratio")|changes))


def _ratio_sources(*, mixed):
    return {
        "eur-collateral":_dated("eur-collateral","EUR",(0,365,880,1642),(1.,.975,.924,.842)),
        "aud-common-collateral":_dated("aud-common-collateral","AUD",(0,364,708,1497),
            (1.,.96,.93,.809),anchor=ASOF+timedelta(days=3) if mixed else ASOF,
            clock="A360" if mixed else "A365F"),
        "eur-common-collateral":_dated("eur-common-collateral","EUR",(0,477,930,1822),
            (1.,.965,.92,.784),anchor=ASOF-timedelta(days=2) if mixed else ASOF),
    }


@pytest.mark.parametrize("mixed",[False,True])
def test_discount_ratio_cross_currency_native_numeric_time_without_resampling(mixed):
    spec=_ratio()
    sources=_ratio_sources(mixed=mixed)
    transport, receipt = build_native_secondary_curve(asof=ASOF,recipe=spec,dependencies=sources)
    view=receipt.view
    b,n,d=tuple(_native(sources[key]) for key in secondary_dependencies(spec))
    times={0.,.031,6.234567}
    for c in (b,n,d):
        for knot in c.times():
            times.add(knot)
            if knot>0.:
                times.update((knot-1e-8,knot+1e-8))
    times.update(i/365 for i in range(0,3001,7))
    grid=tuple(sorted(times))
    assert view.discounts_at(grid)==pytest.approx(
        tuple(b.discount(t)*n.discount(t)/d.discount(t) for t in grid),abs=2e-15,rel=2e-14)
    qdate=ASOF+timedelta(days=600)
    t=b.timeFromReference(ql.Date.from_date(qdate))
    assert view.discount(qdate)==pytest.approx(b.discount(t)*n.discount(t)/d.discount(t),abs=2e-15)
    assert view.currency=="AUD" and view.anchor_date==ASOF
    assert dict(receipt.dependency_identities)=={
        key:curve.resolve(curve.knots[0][0]).source_identity for key,curve in sources.items()}
    if mixed:
        assert transport is None and "mixed" in receipt.transport_reason
        assert not view.knots
        # Different clocks mean evaluating each source at the same calendar
        # date silently prices the wrong collateral economics.
        day=ql.Date.from_date(qdate)
        assert abs(view.discount(qdate)-b.discount(day)*n.discount(day)/d.discount(day))>1e-4
    else:
        assert transport is not None and receipt.transport_reason is None
        assert receipt.source_identity==transport.resolve(ASOF).source_identity
        assert tuple(day for day,_ in transport.knots)==tuple(sorted(
            {day for source in sources.values() for day,_ in source.knots}))
        frozen=_native(transport)
        assert tuple(frozen.discount(t) for t in grid)==pytest.approx(view.discounts_at(grid),abs=2e-14)
        with pytest.raises(ValueError,match="differ"):
            replace(view,knots=(*view.knots[:-1],(view.knots[-1][0],view.knots[-1][1]+.01)))


def test_mixed_flat_anchor_and_chained_ratio_stay_exact_views():
    sources={}
    recipes=(_flat("eur-collateral","EUR",.03),
             _flat("aud-common-collateral","AUD",.05,anchor=ASOF+timedelta(days=3),clock="A360"),
             _flat("eur-common-collateral","EUR",.04))
    for spec in recipes:
        transport,receipt=build_native_secondary_curve(asof=ASOF,recipe=spec,dependencies={})
        sources[spec.curve_id]=receipt.view
        if spec.anchor_date!=ASOF:
            assert transport is None and "anchor" in receipt.transport_reason
    first=_ratio()
    transport,receipt=build_native_secondary_curve(asof=ASOF,recipe=first,dependencies=sources)
    assert transport is None
    assert receipt.view.discount(3.14159)==pytest.approx(exp(-.04*3.14159),abs=1e-15)
    second=DiscountRatioRecipe(
        curve_id="repeated",currency="AUD",base_curve_id="eur-collateral",
        numerator_curve_id=first.curve_id,denominator_curve_id="eur-collateral",
        provenance="chained")
    assert secondary_dependencies(second)==("eur-collateral",first.curve_id)
    transport2,receipt2=build_native_secondary_curve(asof=ASOF,recipe=second,
        dependencies={**sources,first.curve_id:receipt.view})
    assert transport2 is None
    assert receipt2.view.discount(5.4321)==pytest.approx(receipt.view.discount(5.4321),abs=2e-15)


def _bma_recipe(index_name="USD-LIBOR-3M",*,payment_terms=None,**changes):
    return BmaRatioRecipe(**(dict(
        curve_id="municipal",currency="USD",quotes=tuple(NativeBmaRatioQuote(
            quote_id=f"quote-{i}Y",bma_period="3M",tenor=f"{i}Y",ratio=value)
            for i,value in enumerate((.7,.75,.8),1)),
        discount_curve_id="discount",projection_curve_id="projection",index_name=index_name,
        bma_index_name="USD-SIFMA",bma_settlement_days=1,index_settlement_days=5,
        index_payment_period="6M",bma_schedule_convention="MF",payment_terms=payment_terms,
        use_at_par_coupons=True,extrapolate=True,provenance="native BMA raw source-style inputs"
    )|changes))


@pytest.mark.parametrize(("index_name","native_knots","lockout"),[
    ("USD-LIBOR-3M",(.98266938392903325,.94495798178519896,.9088444881584623),0),
    ("USD-SOFR",(.98288094309092999,.94512004155705365,.90901219151927082),2),
])
def test_bma_explicit_payment_roles_against_independent_pinned_native_ore(
        index_name,native_knots,lockout):
    # Same source inputs as the independent pinned bf423b2 C++ helper
    # experiment. Native knot values are verification only, never inputs.
    recipe=_bma_recipe(index_name,payment_terms=NativeBmaPaymentTerms(
        bma_payment_calendar="TARGET",bma_payment_convention="Following",bma_payment_lag=3,
        index_payment_calendar="US",index_payment_convention="Following",
        index_payment_lag=2,overnight_lockout_days=lockout))
    discount=_dated("discount","USD",(0,340,880,1826),(1.,.993,.951,.902))
    projection=_dated("projection","USD",(0,364,715,1826),(1.,.977,.931,.815),clock="A360")
    qasof=ql.Date.from_date(ASOF)
    bma=ql.BMAIndex()
    history={("USD-SIFMA",(qasof-i).to_date()):.021 for i in range(1,41)
             if bma.isValidFixingDate(qasof-i)}
    # Ensure native process history is isolated from source observations.
    stale=next(iter(history))[1]
    original=tuple(zip(bma.timeSeries().dates(),bma.timeSeries().values()))
    original_date=ql.Settings.instance().evaluationDate
    original_mode=ql.IborCoupon.usingAtParCoupons()
    try:
        bma.addFixing(ql.Date.from_date(stale),.999,True)
        expected_history=tuple(zip(bma.timeSeries().dates(),bma.timeSeries().values()))
        transport,receipt=build_native_secondary_curve(asof=ASOF,recipe=recipe,
            dependencies={"discount":discount,"projection":projection},fixings=history)
        assert tuple(zip(bma.timeSeries().dates(),bma.timeSeries().values()))==expected_history
        assert ql.Settings.instance().evaluationDate==original_date
        assert ql.IborCoupon.usingAtParCoupons()==original_mode
    finally:
        bma.clearFixings()
        if original:
            bma.addFixings([d for d,_ in original],[v for _,v in original])
    assert transport is not None and receipt.transport_reason is None
    assert [ql.Date.from_date(d).serialNumber() for d,_ in transport.knots]==[42405,42782,43146,43510]
    assert [df for _,df in transport.knots]==pytest.approx((1.,*native_knots),abs=3e-12,rel=0.)
    assert max(abs(p.residual) for p in receipt.pillars)<1e-8
    assert dict(receipt.dependency_identities)=={
        "discount":discount.resolve(ASOF).source_identity,
        "projection":projection.resolve(ASOF).source_identity}
    assert any("ignores" in note for note in receipt.notes)
    assert dict(receipt.source_fixings)["USD-SIFMA"]==tuple(sorted(
        (d,v) for (index,d),v in history.items() if index=="USD-SIFMA"))
    assert receipt.view.discount(2.123)==pytest.approx(_native(transport).discount(2.123),abs=1e-15)


def test_bma_plain_ql_swap_fair_ratio_and_explicit_reference_dependency():
    recipe=_bma_recipe(
        bma_settlement_days=4,index_settlement_days=2,index_payment_period="3M",
        quotes=(NativeBmaRatioQuote(quote_id="1Y",bma_period="3M",tenor="1Y",ratio=.8),))
    def dependency(key,rate):
        return build_native_secondary_curve(asof=ASOF,recipe=_flat(key,"USD",rate),dependencies={})[0]
    sources={"discount":dependency("discount",.01),"projection":dependency("projection",.02)}
    curve,receipt=build_native_secondary_curve(asof=ASOF,recipe=recipe,dependencies=sources)
    alternate,_=build_native_secondary_curve(asof=ASOF,recipe=recipe,
        dependencies={**sources,"projection":dependency("projection",.06)})
    assert abs(curve.knots[-1][1]-alternate.knots[-1][1])>.001
    day=ql.Date.from_date(ASOF)
    settings=ql.Settings.instance()
    old_date=settings.evaluationDate
    old_mode=ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate=day
        ql.IborCoupon.createAtParCoupons()
        bma=ql.BMAIndex(ql.YieldTermStructureHandle(_native(curve)))
        reference=ql.USDLibor(ql.Period("3M"),ql.YieldTermStructureHandle(_native(sources["projection"])))
        joint=ql.JointCalendar(bma.fixingCalendar(),reference.fixingCalendar(),ql.JoinHolidays)
        first=joint.adjust(day)
        bma_start=bma.fixingCalendar().advance(first,4,ql.Days)
        ref_start=reference.fixingCalendar().advance(first,2,ql.Days)
        def schedule(start,calendar,bdc):
            return ql.Schedule(start,start+ql.Period("1Y"),ql.Period("3M"),calendar,
                               bdc,bdc,ql.DateGeneration.Backward,False)
        instrument=ql.BMASwap(
            ql.Swap.Payer,1.,schedule(ref_start,reference.fixingCalendar(),reference.businessDayConvention()),
            .8,0.,reference,reference.dayCounter(),
            schedule(bma_start,bma.fixingCalendar(),ql.ModifiedFollowing),bma,bma.dayCounter())
        instrument.setPricingEngine(ql.DiscountingSwapEngine(
            ql.YieldTermStructureHandle(_native(sources["discount"]))))
        assert instrument.fairLiborFraction()==pytest.approx(.8,abs=1e-10)
    finally:
        settings.evaluationDate=old_date
        (ql.IborCoupon.createAtParCoupons if old_mode else ql.IborCoupon.createIndexedCoupons)()
    assert abs(receipt.pillars[0].residual)<1e-10


def test_invalid_secondary_dependencies_are_fail_closed():
    with pytest.raises(ValueError,match="itself"):
        _ratio(base_curve_id="AUD-collateralized-EUR")
    sources=_ratio_sources(mixed=False)
    with pytest.raises(ValueError,match="missing"):
        build_native_secondary_curve(asof=ASOF,recipe=_ratio(),dependencies={})
    wrong_ccy=replace(sources["eur-common-collateral"],currency="GBP")
    with pytest.raises(ValueError,match="currencies"):
        build_native_secondary_curve(asof=ASOF,recipe=_ratio(),
            dependencies={**sources,"eur-common-collateral":wrong_ccy})
    with pytest.raises(ValueError,match="identity"):
        build_native_secondary_curve(asof=ASOF,recipe=_ratio(),
            dependencies={**sources,"eur-common-collateral":sources["eur-collateral"]})
    with pytest.raises(ValueError,match="extrapolating"):
        build_native_secondary_curve(asof=ASOF,recipe=_ratio(),
            dependencies={**sources,"eur-collateral":replace(sources["eur-collateral"],extrapolate=False)})
    with pytest.raises(ValueError,match="currency"):
        _bma_recipe(currency="EUR")
    with pytest.raises(ValueError,match="overnight"):
        _bma_recipe("USD-SOFR")
    with pytest.raises(ValueError,match="unique"):
        _bma_recipe(quotes=(_bma_recipe().quotes[0],)*2)
    with pytest.raises(ValueError,match="horizon"):
        replace(_flat("flat","EUR",.01),end_date=ASOF)


def test_bma_missing_explicit_fixings_cannot_borrow_ambient_history():
    recipe=_bma_recipe(payment_terms=NativeBmaPaymentTerms(
        bma_payment_calendar="US-GOV",bma_payment_convention="Following",bma_payment_lag=0,
        index_payment_calendar="US",index_payment_convention="Following",index_payment_lag=2))
    discount=_dated("discount","USD",(0,340,880,1826),(1.,.993,.951,.902))
    projection=_dated("projection","USD",(0,364,715,1826),(1.,.977,.931,.815),clock="A360")
    dependencies={"discount":discount,"projection":projection}
    bma=ql.BMAIndex()
    anchor=ql.Date.from_date(ASOF)
    dates=tuple(anchor-i for i in range(1,41) if bma.isValidFixingDate(anchor-i))
    original=tuple(zip(bma.timeSeries().dates(),bma.timeSeries().values()))
    previous_date=ql.Settings.instance().evaluationDate
    previous_mode=ql.IborCoupon.usingAtParCoupons()
    previous_enforce=ql.Settings.instance().enforcesTodaysHistoricFixings
    try:
        bma.clearFixings()
        bma.addFixings(list(dates),[.021]*len(dates))
        with pytest.raises((ValueError,RuntimeError),match="(?i)(fixing|bootstrapped)"):
            build_native_secondary_curve(asof=ASOF,recipe=recipe,dependencies=dependencies,fixings={})
        assert tuple(bma.timeSeries().dates())==tuple(sorted(dates))
        assert ql.Settings.instance().evaluationDate==previous_date
        assert ql.IborCoupon.usingAtParCoupons()==previous_mode
        assert ql.Settings.instance().enforcesTodaysHistoricFixings==previous_enforce
        source={("USD-SIFMA",d.to_date()):.021 for d in dates}
        first,receipt1=build_native_secondary_curve(asof=ASOF,recipe=recipe,
            dependencies=dependencies,fixings=source)
        shifted={key:.022 for key in source}
        second,receipt2=build_native_secondary_curve(asof=ASOF,recipe=recipe,
            dependencies=dependencies,fixings=shifted)
        assert first.knots!=second.knots
        assert receipt1.source_identity!=receipt2.source_identity
    finally:
        bma.clearFixings()
        if original:
            bma.addFixings([d for d,_ in original],[v for _,v in original])
