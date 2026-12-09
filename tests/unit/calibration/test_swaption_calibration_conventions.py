"""Native QuantLib helper targets for selected indexed and at-par stub coupons."""
from datetime import date
from math import exp
from dataclasses import replace

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.calibration.lgm import calibrate_lgm,compile_instrument,price_swaption,source_curve_digest
from ingot.calibration.lgm.types import LGMCalibrationSpec,SwaptionConvention,SwaptionModelProfile,SwaptionQuote
from ingot.calibration.lgm.pro_rata_fit import fit_pro_rata_lgm
from ingot.curve_views import ContinuousCurveView
from ingot.simulation import LGMParams,SimulationGrid

ASOF=date(2024,1,3)
EXPIRY=date(2024,6,3)
START=date(2024,6,5)
END=date(2029,8,20)  # irregular final coupon: actual index maturity differs
VOL=.008


def _date(d): return ql.Date(d.day,d.month,d.year)
def _pydate(d): return date(d.year(),d.month(),d.dayOfMonth())


def _curve(rate,clock,provenance):
    dc=ql.Actual360() if clock=="ACT/360" else ql.Actual365Fixed()
    term=ql.FlatForward(_date(ASOF),rate,dc,ql.Continuous)
    horizon=10.
    return term,ContinuousCurveView(ASOF,clock,"FlatForward",horizon,provenance,
        lambda day:dc.yearFraction(_date(ASOF),_date(day)),lambda time:float(term.discount(time)),
        ((0.,1.),(horizon,float(term.discount(horizon)))))


def _convention(mode):
    return SwaptionConvention(SwaptionModelProfile("EUR","TARGET","EUR-CMS-30Y","EUR-EURIBOR-6M"),
        fixed_frequency="1Y",fixed_day_count="ACT/365F",model_day_count="ACT/360",
        floating_frequency="6M",floating_day_count="ACT/360",coupon_projection=mode,
        smile_policy="flat_normal")


def _native_helper(discount,projection,strike=None):
    return ql.SwaptionHelper(_date(EXPIRY),_date(END),ql.QuoteHandle(ql.SimpleQuote(VOL)),
        ql.Euribor6M(ql.YieldTermStructureHandle(projection)),ql.Period(1,ql.Years),
        ql.Actual365Fixed(),ql.Actual360(),ql.YieldTermStructureHandle(discount),
        ql.BlackCalibrationHelper.PriceError,ql.nullDouble() if strike is None else strike,1.,ql.Normal)


@pytest.mark.parametrize("mode",["indexed","at_par"])
@pytest.mark.parametrize("different_curve_clock",[False,True])
def test_irregular_stub_native_helper_and_same_explicit_projection(mode,different_curve_clock):
    qdiscount,discount=_curve(.016,"ACT/360","raw-discount")
    qprojection,projection=(_curve(.027,"ACT/365F","raw-projection") if different_curve_clock else (qdiscount,discount))
    quote=SwaptionQuote("native-irregular",EXPIRY,START,END,None,VOL,payer=False)
    convention=_convention(mode)
    original=ql.Settings.instance().evaluationDate
    at_par=ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate=_date(ASOF)
        (ql.IborCoupon.createAtParCoupons if mode=="at_par" else ql.IborCoupon.createIndexedCoupons)()
        helper=_native_helper(qdiscount,qprojection)
        target=helper.marketValue()
        native=helper.swaption().underlying()
        compiled=compile_instrument(quote,ASOF,discount,convention,projection_curve=projection)
        assert compiled.forward==pytest.approx(native.fairRate(),abs=1e-13)
        assert compiled.quote.strike==pytest.approx(helper.swaptionStrike(),abs=1e-13)
        assert compiled.annuity==pytest.approx(abs(native.fixedLegBPS())/1e-4,abs=1e-13)
        assert compiled.target_price==pytest.approx(target,abs=1e-13)
        assert tuple(_pydate(c.date()) for c in native.fixedLeg())==compiled.schedule.payment_dates
        assert tuple(_pydate(c.date()) for c in native.floatingLeg())==tuple(c.payment_date for c in compiled.floating_schedule)
        for raw,coupon in zip(native.floatingLeg(),compiled.floating_schedule,strict=True):
            native_coupon=ql.as_floating_rate_coupon(raw)
            assert _pydate(native_coupon.fixingDate())==coupon.fixing_date
            assert _pydate(native_coupon.accrualStartDate())==coupon.accrual_start
            assert _pydate(native_coupon.accrualEndDate())==coupon.accrual_end
            forward=(projection.discount_date(coupon.value_date)/projection.discount_date(coupon.projection_maturity_date)-1)/coupon.projection_accrual
            assert forward==pytest.approx(native_coupon.indexFixing(),abs=3e-13)
            assert native_coupon.accrualPeriod()==pytest.approx(coupon.coupon_accrual,abs=1e-15)
        last=compiled.floating_schedule[-1]
        assert last.index_maturity_date!=last.accrual_end
        if mode=="indexed": assert last.projection_maturity_date==last.index_maturity_date
        else: assert last.projection_maturity_date!=last.index_maturity_date
        # Opposite global settings must not accidentally select a target
        # coupon convention; source config is explicit and never mutates it.
        (ql.IborCoupon.createIndexedCoupons if mode=="at_par" else ql.IborCoupon.createAtParCoupons)()
        selected=ql.IborCoupon.usingAtParCoupons()
        implicit=compile_instrument(quote,ASOF,discount,convention)
        explicit=compile_instrument(quote,ASOF,discount,convention,projection_curve=discount)
        assert ql.IborCoupon.usingAtParCoupons()==selected
        assert implicit.forward==explicit.forward
        assert implicit.projection_forward==explicit.projection_forward==implicit.forward
        assert implicit.target_price==explicit.target_price
        params=LGMParams.constant(.011,.03,model_reference_date=ASOF,model_day_counter="ACT/360")
        assert price_swaption(implicit,ASOF,discount,params)==pytest.approx(
            price_swaption(explicit,ASOF,discount,params,projection_curve=discount),abs=1e-14)
        if not different_curve_clock:
            assert implicit.forward==compiled.forward
            assert implicit.target_price==compiled.target_price
    finally:
        ql.Settings.instance().evaluationDate=original
        (ql.IborCoupon.createAtParCoupons if at_par else ql.IborCoupon.createIndexedCoupons)()


def test_separate_projection_clock_calibration_and_adapter_receipt():
    _,discount=_curve(.016,"ACT/360","discount")
    _,projection=_curve(.027,"ACT/365F","projection")
    quote=SwaptionQuote("different-clocks",EXPIRY,START,END,None,VOL,payer=False)
    instrument=compile_instrument(quote,ASOF,discount,_convention("at_par"),projection_curve=projection)
    spec=LGMCalibrationSpec(ASOF,.03,"ACT/360",source_curve_digest(discount),
                            projection_curve_digest=source_curve_digest(projection))
    fit=calibrate_lgm((instrument,),spec,discount,projection_curve=projection)
    assert fit.success and max(map(abs,fit.price_residuals))<1e-9
    grid=SimulationGrid((ASOF,EXPIRY),(0.,(EXPIRY-ASOF).days/360),"ACT/360")
    params=to_lgm_params(fit,simulation_curve=discount,simulation_grid=grid,simulation_projection_curve=projection)
    assert params.alpha_values==fit.alpha_values
    # The projection clock is authenticated by its own source digest; a
    # nominally similar curve with a different clock cannot be substituted.
    _,wrong_projection=_curve(.027,"ACT/360","projection")
    with pytest.raises(ValueError,match="digest or clock"):
        to_lgm_params(fit,simulation_curve=discount,simulation_grid=grid,simulation_projection_curve=wrong_projection)
    prorata=fit_pro_rata_lgm((instrument,),discount,model_clock="ACT/360",kappa=.03,
        max_alpha=.5,bracket_steps=60,projection_curves={source_curve_digest(projection):projection})
    assert max(map(abs,prorata.price_residuals))<1e-9
