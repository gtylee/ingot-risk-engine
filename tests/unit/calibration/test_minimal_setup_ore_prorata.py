
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from math import erf, exp, pi, sqrt
from pathlib import Path
from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.calibration.lgm.pro_rata import (
    _ProRataPricingTerms, _alpha_zeta, _compile_pricing_terms,
    _exercise_boundary, compile_pro_rata_cashflows, price_pro_rata_swaption)
from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.simulation.lgm import LGM1F, LGMParams


SOURCE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'


def _fixed96_exercise_boundary(terms, zeta):
    def signed_swap(state):
        return sum(c * exp(-h * state - .5 * h * h * zeta)
                   for c, h in zip(terms.coefficients, terms.loadings)) - terms.constant

    width = max(.1, 10. * sqrt(zeta))
    left, right = -width, width
    for _ in range(24):
        if signed_swap(left) > 0 > signed_swap(right):
            break
        left *= 2.
        right *= 2.
    else:
        raise ArithmeticError("reference exercise boundary is unbracketed")
    for _ in range(96):
        middle = .5 * (left + right)
        if signed_swap(middle) > 0:
            left = middle
        else:
            right = middle
    return .5 * (left + right)


@pytest.fixture(scope="module")
def actual():
    return build_minimal_setup_actual_eur_basket(SOURCE, through_date=date(2041,1,1))


@pytest.fixture(scope="module")
def fit(actual):
    configuration = resolve_minimal_setup_lgm_calibration(
        SOURCE, "EUR", actual.discount.source.day_counter)
    return fit_minimal_eur_ore_convention(actual,configuration,max_alpha=.2)


def test_source_clock_and_eleven_market_prices(actual,fit):
    assert fit.model_clock == "ACT/360"
    assert fit.float_spread_mapping == "proRata"
    assert len(fit.alpha_values) == 11
    assert fit.alpha_times[0] == pytest.approx(367/360, abs=1e-14)
    assert actual.basket.instruments[0].expiry_time == pytest.approx(367/365, abs=1e-14)
    assert max(abs(x) for x in fit.price_residuals) < 1e-8
    assert fit.alpha_values[0] == pytest.approx(.002723325977822455, abs=1e-10)
    assert fit.alpha_values[-1] == pytest.approx(.004543448635407187, abs=1e-10)


def test_safeguarded_exercise_root_preserves_legacy_selection(actual):
    source = _ProRataPricingTerms(
        1.0, (.05, .2, .8, 1.4), (1.1, .002, 2.7, .4), 1.35, True)
    cancellation = _ProRataPricingTerms(
        2.0, (.08, .4, 1.1), (1e8, .0001, 1e8), 1.993808e8, False)
    deep_itm = _ProRataPricingTerms(
        1.0, (.1, .3, .7), (1e6, 2e6, 3e6), 1.0, True)
    deep_otm = _ProRataPricingTerms(
        1.0, (.1, .3, .7), (1e-3, .5, 1.2), 10.0, False)
    non_monotone = _ProRataPricingTerms(
        1.0, (.1, .5, 1.0), (2.0, -2.0, 1.0), 1.0, True)
    cases = ((source, .03), (cancellation, .02), (deep_itm, .01),
             (deep_otm, .04), (non_monotone, 1.0))
    for terms, zeta in cases:
        root = _exercise_boundary(terms, zeta)
        reference = _fixed96_exercise_boundary(terms, zeta)
        assert root == pytest.approx(reference, rel=0.0, abs=2e-14)
    # The mixed-sign payoff has three crossings; keep the fixed-bisection
    # selection at the original bracket's first sign transition.
    assert _exercise_boundary(non_monotone, 1.0) == _fixed96_exercise_boundary(
        non_monotone, 1.0)


def test_negative_rate_and_coupon_cashflow_terms_keep_fixed96_price(actual):
    inst = actual.basket.instruments[0]
    source_cashflows = compile_pro_rata_cashflows(
        inst, actual.discount, actual.projection)
    negative_cashflows = replace(source_cashflows,
        settlement_discount=1.001,
        fixed_discounts=tuple(1.0002 + index * .0001
                              for index in range(len(source_cashflows.fixed_discounts))),
        fixed_amount_corrections=tuple(-.0001 - index * 1e-6
                                       for index in range(len(source_cashflows.fixed_amount_corrections))),
        settlement_correction=-.01)
    assert negative_cashflows.settlement_discount > 1.0
    assert all(value > 1.0 for value in negative_cashflows.fixed_discounts)
    assert all(value < 0.0 for value in negative_cashflows.fixed_amount_corrections)
    terms = _compile_pricing_terms(inst, negative_cashflows,
        model_clock="ACT/360", kappa=.03)
    alpha_values = (.003,)
    zeta = _alpha_zeta(terms.expiry, (), alpha_values)
    root = _exercise_boundary(terms, zeta)
    assert root == pytest.approx(_fixed96_exercise_boundary(terms, zeta),
                                 rel=0.0, abs=2e-14)
    actual_price = price_pro_rata_swaption(inst, negative_cashflows, (), alpha_values,
        model_clock="ACT/360", kappa=.03)
    scale = sqrt(zeta)
    if terms.payer:
        reference_price = (terms.constant * .5 * (1. + erf(-root / scale / sqrt(2.)))
            - sum(c * .5 * (1. + erf(-(root + h * zeta) / scale / sqrt(2.)))
                  for c, h in zip(terms.coefficients, terms.loadings)))
    else:
        reference_price = (sum(c * .5 * (1. + erf((root + h * zeta) / scale / sqrt(2.)))
            for c, h in zip(terms.coefficients, terms.loadings))
            - terms.constant * .5 * (1. + erf(root / scale / sqrt(2.))))
    assert actual_price == pytest.approx(reference_price, rel=0.0, abs=2e-13)


def test_prorata_corrections_recover_ql_floating_pv_and_zero_alpha_parity(actual):
    original = ql.Settings.instance().evaluationDate
    original_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate = ql.Date(5,2,2016)
        ql.IborCoupon.createAtParCoupons()
        source_discount = actual.closure.market.discount_curves["EUR"]
        source_projection = actual.closure.market.forwarding_curves["EUR-EURIBOR-6M"]
        q_discount = ql.YieldTermStructureHandle(source_discount)
        q_projection = ql.YieldTermStructureHandle(source_projection)
        for inst,(expiry,term) in zip(actual.basket.instruments,actual.basket.requested_tenors):
            cash = compile_pro_rata_cashflows(inst,actual.discount,actual.projection)
            helper = ql.SwaptionHelper(ql.Period(expiry),ql.Period(term),
                ql.QuoteHandle(ql.SimpleQuote(actual.basket.source_volatility)),
                ql.Euribor6M(q_projection),ql.Period(1,ql.Years),ql.Actual365Fixed(),
                ql.Actual360(),q_discount,ql.BlackCalibrationHelper.PriceError,
                ql.nullDouble(),1.,ql.ShiftedLognormal)
            leg = helper.swaption().underlying().floatingLeg()
            actual_pv = sum(ql.as_floating_rate_coupon(c).amount()
                            * source_discount.discount(c.date()) for c in leg)
            mapped_pv = (cash.settlement_discount-cash.fixed_discounts[-1]
                         +cash.settlement_correction*cash.settlement_discount
                         +sum(s*d for s,d in zip(cash.fixed_amount_corrections,
                                                   cash.fixed_discounts)))
            assert mapped_pv == pytest.approx(actual_pv, abs=1e-12)
            zero = price_pro_rata_swaption(inst,cash,(),(0.,),
                model_clock="ACT/360",kappa=0.03)
            assert zero < 1e-12
    finally:
        ql.Settings.instance().evaluationDate = original
        if original_at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()


def test_analytic_payoff_matches_independent_gaussian_quadrature(actual,fit):
    model = LGM1F(LGMParams(fit.alpha_times,fit.alpha_values,(),(fit.kappa,),
        model_reference_date=date(2016,2,5),model_day_counter="ACT/360"))
    nodes,weights = np.polynomial.legendre.leggauss(128)
    for inst in (actual.basket.instruments[0],actual.basket.instruments[5],
                 actual.basket.instruments[-1]):
        cash = compile_pro_rata_cashflows(inst,actual.discount,actual.projection)
        t = (inst.quote.expiry-inst.asof).days/360.
        zeta = model.zeta(t)
        std = sqrt(zeta)
        h0 = model.H((inst.floating_schedule[0].accrual_start-inst.asof).days/360.)
        hs = [model.H((pay-inst.asof).days/360.)-h0 for pay in inst.schedule.payment_dates]
        coefficients = [(inst.quote.strike*a-s)*d for a,s,d in zip(
            inst.schedule.accrual_fractions,cash.fixed_amount_corrections,cash.fixed_discounts)]
        coefficients[-1] += cash.fixed_discounts[-1]
        constant = (1.+cash.settlement_correction)*cash.settlement_discount
        def payoff(z):
            y = std*z
            signed = sum(c*exp(-h*y-.5*h*h*zeta) for c,h in zip(coefficients,hs))-constant
            return max(-signed if inst.quote.payer else signed,0.)
        # The root is close to zero for ATM instruments. Split at the exact
        # bisection root so the independent Gaussian integral has no kink.
        left,right = -10.,10.
        def signed_z(z):
            y = std*z
            return sum(c*exp(-h*y-.5*h*h*zeta) for c,h in zip(coefficients,hs))-constant
        for _ in range(80):
            mid = (left+right)/2.
            if signed_z(mid)>0: left=mid
            else: right=mid
        root = (left+right)/2.
        integral = 0.
        for a,b in ((-10.,root),(root,10.)):
            zs = (a+b)/2.+(b-a)*nodes/2.
            integral += (b-a)/2.*sum(w*payoff(float(z))*exp(-z*z/2.)/sqrt(2*pi)
                                      for z,w in zip(zs,weights))
        priced = price_pro_rata_swaption(inst,cash,fit.alpha_times,fit.alpha_values,
            model_clock=fit.model_clock,kappa=fit.kappa)
        assert priced == pytest.approx(integral, abs=1e-11)


def test_wrong_clock_or_mapping_source_fails_closed(actual,tmp_path):
    inst = actual.basket.instruments[0]
    cash = compile_pro_rata_cashflows(inst,actual.discount,actual.projection)
    with pytest.raises(ValueError,match="unsupported explicit"):
        price_pro_rata_swaption(inst,cash,(),(.01,),model_clock="ACT/ACT",kappa=.03)
    configuration = resolve_minimal_setup_lgm_calibration(
        SOURCE,"EUR",actual.discount.source.day_counter)
    with pytest.raises(ValueError,match="proRata"):
        fit_minimal_eur_ore_convention(actual,
            replace(configuration,float_spread_mapping="nextCoupon"),max_alpha=.2)
    source = tmp_path/"simulation.xml"
    root=ET.parse(SOURCE/"simulation.xml").getroot()
    root.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']/Reversion/ReversionType").text="Hagan"
    source.write_bytes(ET.tostring(root,encoding="utf-8",xml_declaration=True))
    with pytest.raises(ValueError,match="unsupported ORE LGM setting Reversion/ReversionType"):
        resolve_minimal_setup_lgm_calibration(
            tmp_path,"EUR",actual.discount.source.day_counter)


def test_exact_date_coterminal_final_stub_prorata_recovers_ql_floating_pv(actual):
    from datetime import timedelta
    from ingot.calibration.lgm.swaption import compile_instrument

    original = ql.Settings.instance().evaluationDate
    at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        ql.Settings.instance().evaluationDate=ql.Date(5,2,2016)
        ql.IborCoupon.createAtParCoupons()
        base=actual.basket.instruments[0]
        # Extend an otherwise regular coterminal swap to a short final stub.
        index_conventions=ql.Euribor6M()
        end=index_conventions.fixingCalendar().adjust(
            ql.Date.from_date(base.quote.swap_end+timedelta(days=9)),
            index_conventions.businessDayConvention())
        quote=replace(base.quote, quote_id="exact-date-stub", strike=None,
                      swap_end=date(end.year(),end.month(),end.dayOfMonth()))
        inst=compile_instrument(quote,base.asof,actual.discount,base.convention,
                                projection_curve=actual.projection)
        cash=compile_pro_rata_cashflows(inst,actual.discount,actual.projection)
        assert len(inst.floating_schedule)<cash.floating_to_fixed_ratio*len(inst.schedule.payment_dates)
        source_discount=actual.closure.market.discount_curves["EUR"]
        source_projection=actual.closure.market.forwarding_curves["EUR-EURIBOR-6M"]
        index=ql.Euribor6M(ql.YieldTermStructureHandle(source_projection))
        schedule=ql.Schedule(ql.Date.from_date(quote.swap_start),ql.Date.from_date(quote.swap_end),
            index.tenor(),index.fixingCalendar(),index.businessDayConvention(),
            index.businessDayConvention(),ql.DateGeneration.Forward,False)
        leg=ql.IborLeg([1.],schedule,index,paymentConvention=index.businessDayConvention())
        ql_pv=sum(c.amount()*source_discount.discount(c.date()) for c in leg)
        prorata=(cash.settlement_discount-cash.fixed_discounts[-1]
            +cash.settlement_correction*cash.settlement_discount
            +sum(s*d for s,d in zip(cash.fixed_amount_corrections,cash.fixed_discounts)))
        assert prorata==pytest.approx(ql_pv,abs=2e-12)
    finally:
        ql.Settings.instance().evaluationDate=original
        if at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()
