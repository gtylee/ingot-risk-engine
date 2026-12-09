"""Independent LGM mixed-book attribution and credit boundary checks."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import (
    BondContract, BondExposureAttribution, MixedAssetLgmRequest,
    NativeBondSecuritySettings, NativeCreditConfiguration, NativeProductMarketInputs,
    Portfolio, ScheduleTerms, run_mixed_asset_lgm,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.products.bond import price_bond
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
from tests.unit.numerical.test_lgm_xva_aad import request as single_request, ASOF


def _zero(req, *, trade_id="bond", holdings=1., foreign=True):
    ccy=req.model.currencies[-1] if foreign else req.context.base_currency
    calendar="US" if ccy=="USD" else "UK"
    return BondContract(trade_id=trade_id,security_id="same-security",currency=ccy,
        issue_date=date(2023,1,2),maturity_date=date(2025,8,4),settlement_days=2,
        settlement_calendar=calendar,face_amount=1e6,holdings=holdings,
        reference_curve_id=req.model.model_discount_curves[ccy],coupon_terms=None)


def _frn(req, *, holdings=1.):
    ccy=req.model.currencies[-1]
    calendar="US" if ccy=="USD" else "UK"
    index=next(k for k in req.market_configuration.projection_curves if k.startswith(ccy+"-"))
    coupon=ScheduleTerms(start=ASOF,end=date(2025,10,6),tenor="3M",calendar=calendar,
        convention="MF",term_convention="MF",rule="Forward",end_of_month=False,
        payment_lag=0,payment_calendar=calendar,payment_convention="MF",
        coupon_day_count="A365F",notional=1e6,payer=False,index_name=index,spread=.002)
    return replace(_zero(req,trade_id="frn",holdings=holdings),issue_date=ASOF,
        maturity_date=coupon.end,coupon_terms=coupon)


def _holding(trade_id="bond", *, sleeve="holdings"):
    return BondExposureAttribution(trade_id=trade_id,purpose="holding_sleeve",
        provenance="declared investment holding",sleeve_id=sleeve)


def _envelope(trade_id="bond", *, cp="cp",net="net"):
    return BondExposureAttribution(trade_id=trade_id,purpose="ore_envelope_validation",
        provenance="explicit independent source envelope",counterparty=cp,netting_set=net)


def _mixed(req, trades, attributions, *, derivative_credit=None, envelope_credit=None,
           product_market=NativeProductMarketInputs()):
    return MixedAssetLgmRequest(context=req.context,portfolio=Portfolio(tuple(trades)),
        market=req.market,market_configuration=req.market_configuration,model=req.model,
        scenario=req.scenario,spots=getattr(req,"spots",()),settings=req.settings,
        derivative_credit=derivative_credit,envelope_credit=envelope_credit,
        bond_attributions=tuple(attributions),product_market=product_market)


def _compare_xva_to_hand(result, credit):
    """Independent endpoint survival integration on signed (not gross) raw paths."""
    exposure, xva=result
    raw=exposure.raw_cube.marks.array
    dfl=exposure.deflated_cube.values.array
    for row in credit.netting_sets:
        indices=[i for i,net in enumerate(exposure.assignments.netting_sets) if net==row.netting_set]
        signed=np.sum(dfl[indices],axis=0)
        pos=np.mean(np.maximum(signed,0.),axis=0)
        neg=np.mean(np.maximum(-signed,0.),axis=0)
        cp_surv=np.asarray([row.counterparty_curve.survival(d) for d in exposure.raw_cube.dates])
        own_surv=np.asarray([row.own_curve.survival(d) for d in exposure.raw_cube.dates])
        expected_cva=np.sum(pos[1:]*(cp_surv[:-1]-cp_surv[1:]))*(1-row.counterparty_recovery)
        expected_dva=np.sum(neg[1:]*(own_surv[:-1]-own_surv[1:]))*(1-row.own_recovery)
        assert xva.by_netting_set[row.netting_set].cva==pytest.approx(expected_cva,abs=1e-8,rel=1e-12)
        assert xva.by_netting_set[row.netting_set].dva==pytest.approx(expected_dva,abs=1e-8,rel=1e-12)
        raw_signed=np.sum(raw[indices],axis=0)
        np.testing.assert_allclose(exposure.profiles[row.netting_set].epe,
            np.mean(np.maximum(raw_signed,0.),axis=0),atol=1e-7,rtol=1e-12)
        np.testing.assert_allclose(exposure.profiles[row.netting_set].ene,
            np.mean(np.maximum(-raw_signed,0.),axis=0),atol=1e-7,rtol=1e-12)


def test_holdings_cannot_change_derivative_xva_on_frozen_common_grid_and_foreign_fx_once():
    req=cross_request(paths=32)
    long=_zero(req,holdings=1.4)
    short=replace(long,trade_id="short",holdings=-2.)
    source=_mixed(req,(*req.portfolio.trades,long,short),(_holding(),_holding("short")),
        derivative_credit=req.credit)
    result=run_mixed_asset_lgm(source)
    assert result.envelope_scope is None and result.envelope_xva is None
    assert result.derivative_exposure.raw_cube.trade_ids==tuple(t.trade_id for t in req.portfolio.trades)
    assert result.bond_marks.trade_ids==("bond","short")
    assert result.holding_sleeves["holdings"].trade_ids==("bond","short")
    sleeve=result.holding_sleeves["holdings"]
    assert sleeve.currency==req.context.base_currency and sleeve.mean[0]<0
    np.testing.assert_array_equal(sleeve.signed_marks.array,
                                  np.sum(result.bond_marks.marks.array,axis=0))
    np.testing.assert_allclose(sleeve.q95,np.quantile(sleeve.signed_marks.array,.95,axis=0),atol=1e-9)
    # Independent deterministic bond PV in foreign currency, converted once.
    bond_pv=price_bond(long,req.market,use_at_par_coupons_trades=False).signed_npv
    assert result.bond_marks.marks.array[0,0,0]==pytest.approx(bond_pv*req.spots[0].rate,abs=1e-8)
    assert np.all(result.bond_marks.marks.array[:,:,result.paths.grid.calendar_dates.index(long.maturity_date):]==0)
    # Preserve every union event date, so both standalone and mixed draw the
    # same points even though a bond-only payment extends the derivative grid.
    fixed_grid=replace(req.scenario,observation_dates=result.paths.grid.calendar_dates)
    paths,derivatives,xva=run_cross_currency_lgm(replace(req,scenario=fixed_grid))
    assert paths.identity==result.paths.identity
    np.testing.assert_array_equal(derivatives.raw_cube.marks.array,result.derivative_exposure.raw_cube.marks.array)
    assert xva==result.derivative_xva
    shifted=replace(source,portfolio=Portfolio((*req.portfolio.trades,replace(long,holdings=800.),short)))
    other=run_mixed_asset_lgm(shifted)
    assert other.paths.identity==result.paths.identity
    assert other.derivative_xva==result.derivative_xva
    np.testing.assert_array_equal(other.derivative_exposure.raw_cube.marks.array,
                                  result.derivative_exposure.raw_cube.marks.array)
    assert other.holding_sleeves["holdings"].mean[0]!=sleeve.mean[0]


def test_foreign_frn_and_derivatives_share_fixings_payment_dates_and_one_numeraire():
    req=cross_request(paths=32)
    frn=_frn(req)
    index=frn.floating_indices[0]
    # The first reset is at or before as-of: explicitly supplied observation.
    from ingot.cashflows.schedules import compile_schedule
    first=compile_schedule(frn.coupon_terms)[0]
    if first.index_dates.fixing_date<=ASOF:
        req=replace(req,market=replace(req.market,fixings={
            (index,first.index_dates.fixing_date):.037}),settings=replace(req.settings,today_fixing="historical"))
    source=_mixed(req,(*req.portfolio.trades,frn),(_envelope("frn"),),
        derivative_credit=req.credit,envelope_credit=req.credit)
    result=run_mixed_asset_lgm(source)
    assert result.envelope_scope=="ore_source_envelope_validation_not_contractual_counterparty_xva"
    assert set(result.envelope_exposure.raw_cube.trade_ids)=={t.trade_id for t in req.portfolio.trades}|{"frn"}
    assert "frn" not in result.derivative_exposure.raw_cube.trade_ids
    assert result.holding_sleeves=={}
    paths=result.paths
    for exposure in (result.derivative_exposure,result.envelope_exposure):
        raw=exposure.raw_cube.marks.array
        np.testing.assert_array_equal(exposure.deflated_cube.values.array,
            raw/paths.numeraires[paths.measure_currency].T[None,:,:])
    deterministic=price_bond(frn,req.market,
        projection_curve_ids={index:req.market_configuration.projection_curves[index]},
        use_at_par_coupons_trades=False, today_fixing=req.settings.today_fixing)
    assert result.bond_marks.marks.array[0,0,0]==pytest.approx(
        deterministic.signed_npv*req.spots[0].rate,rel=1e-12,abs=1e-7)
    for coupon in compile_schedule(frn.coupon_terms):
        assert coupon.payment_date in paths.grid.calendar_dates
        if coupon.index_dates.fixing_date>ASOF:
            assert coupon.index_dates.fixing_date in paths.grid.calendar_dates
    _compare_xva_to_hand((result.derivative_exposure,result.derivative_xva),req.credit)
    _compare_xva_to_hand((result.envelope_exposure,result.envelope_xva),req.credit)


def test_near_offset_envelopes_net_before_positive_parts_and_zero_hazard():
    req=single_request()
    long=_zero(req)
    # Two distinct holdings of the same security, near cancellation. No
    # inferred netting identity from their shared security ID.
    short=replace(long,trade_id="short",holdings=-.999999)
    source=_mixed(req,(long,short),(_envelope(),_envelope("short")),envelope_credit=req.credit)
    result=run_mixed_asset_lgm(source)
    assert result.derivative_xva is None and result.derivative_exposure is None
    assert result.envelope_xva.cva>0 and result.envelope_xva.cva<1.
    assert result.envelope_xva.dva==0
    _compare_xva_to_hand((result.envelope_exposure,result.envelope_xva),req.credit)
    net=result.envelope_exposure.profiles["net"]
    assert 0<net.epe[0]<2.
    assert abs(result.bond_marks.marks.array[0,0,0])>100000
    cp=req.credit.netting_sets[0]
    # Zero hazards in both curves yield exactly zero CVA/DVA, even with
    # substantial pathwise values and nonzero recoveries.
    zero_credit=NativeCreditConfiguration((replace(cp,
        counterparty_curve=replace(cp.counterparty_curve,rates=(0.,0.)),
        own_curve=replace(cp.own_curve,rates=(0.,0.))),))
    zero=run_mixed_asset_lgm(replace(source,envelope_credit=zero_credit))
    assert zero.envelope_xva.cva==zero.envelope_xva.dva==0.
    np.testing.assert_array_equal(zero.bond_marks.marks.array,result.bond_marks.marks.array)


def test_attribution_and_credit_fail_before_scenario_work():
    req=single_request()
    bond=_zero(req)
    derivative=req.portfolio.trades[0]
    good=_mixed(req,(derivative,bond),(_holding(),),derivative_credit=req.credit)
    with pytest.raises(ValueError,match="exactly one explicit attribution"):
        replace(good,bond_attributions=())
    with pytest.raises(ValueError,match="exactly one explicit attribution"):
        replace(good,bond_attributions=(_holding(),_holding()))
    with pytest.raises(ValueError,match="holding_sleeve"):
        replace(_holding(),netting_set="net")
    with pytest.raises(ValueError,match="envelope_validation"):
        replace(_envelope(),counterparty=None)
    with pytest.raises(UnsupportedAnalyticsError,match="contractual counterparty"):
        BondExposureAttribution(trade_id="bond",purpose="contractual_counterparty",provenance="test")
    with pytest.raises(ValueError,match="static netting-set credit"):
        replace(good,derivative_credit=None)
    with pytest.raises(ValueError,match="only permitted"):
        replace(good,envelope_credit=req.credit)
    with pytest.raises(ValueError,match="static netting-set credit"):
        replace(good,bond_attributions=(_envelope(),))
    with pytest.raises(ValueError,match="cannot mix counterparties"):
        replace(good,bond_attributions=(_envelope(cp="different-cp"),),envelope_credit=req.credit)
    with pytest.raises(ValueError,match="cover each portfolio netting set exactly"):
        replace(good,bond_attributions=(_envelope(net="different-net"),),envelope_credit=req.credit)
    with pytest.raises(ValueError,match="cover each portfolio netting set exactly"):
        replace(good,derivative_credit=NativeCreditConfiguration(
            (req.credit.netting_sets[0],replace(req.credit.netting_sets[0],netting_set="y"))))
    with pytest.raises(ValueError,match="unique"):
        Portfolio((bond,replace(bond,holdings=-5.)))
    with pytest.raises(UnsupportedAnalyticsError,match="issuer default"):
        replace(good,portfolio=Portfolio((derivative,replace(bond,credit_curve_id="issuer"))))
    with pytest.raises(UnsupportedAnalyticsError,match="nonzero security spread"):
        replace(good,product_market=NativeProductMarketInputs(
            bond_security=(NativeBondSecuritySettings(bond.security_id,.01),)))


def test_distinct_envelope_credit_and_assignments_cannot_leak_into_ordinary_xva():
    req=single_request()
    trade=req.portfolio.trades[0]
    envelope_bond=_zero(req,trade_id="envelope-same-net")
    second_bond=replace(envelope_bond,trade_id="envelope-second-net",holdings=2.)
    sleeve_bond=replace(envelope_bond,trade_id="sleeve-only",holdings=-8.)
    base_credit=req.credit.netting_sets[0]
    changed_credit=replace(base_credit,
        counterparty_curve=replace(base_credit.counterparty_curve,rates=(.10,.10)))
    separate_credit=replace(changed_credit,netting_set="other-net",counterparty="other-cp",
        counterparty_curve=replace(changed_credit.counterparty_curve,obligor="other-cp"))
    envelope=NativeCreditConfiguration((separate_credit,changed_credit))
    source=_mixed(req,(envelope_bond,trade,sleeve_bond,second_bond),
        (_holding("sleeve-only"),_envelope("envelope-second-net",net="other-net",cp="other-cp"),
         _envelope("envelope-same-net")),derivative_credit=req.credit,envelope_credit=envelope)
    result=run_mixed_asset_lgm(source)
    assert result.derivative_exposure.raw_cube.trade_ids==(trade.trade_id,)
    assert result.envelope_exposure.raw_cube.trade_ids==(
        "envelope-same-net",trade.trade_id,"envelope-second-net")
    assert tuple(result.envelope_xva.by_netting_set)==("other-net","net")
    assert result.holding_sleeves["holdings"].trade_ids==("sleeve-only",)
    assert result.bond_marks.trade_ids==("envelope-same-net","sleeve-only","envelope-second-net")
    _compare_xva_to_hand((result.envelope_exposure,result.envelope_xva),envelope)
    _compare_xva_to_hand((result.derivative_exposure,result.derivative_xva),req.credit)
    alternative=NativeCreditConfiguration((separate_credit,base_credit))
    other=run_mixed_asset_lgm(replace(source,envelope_credit=alternative))
    assert other.derivative_xva==result.derivative_xva
    assert other.envelope_xva.by_netting_set["net"].cva!=result.envelope_xva.by_netting_set["net"].cva
    assert other.envelope_xva.by_netting_set["other-net"]==result.envelope_xva.by_netting_set["other-net"]
    with pytest.raises(ValueError,match="counterparty/reference date"):
        replace(source,envelope_credit=NativeCreditConfiguration((
            replace(separate_credit,counterparty="cp",
                counterparty_curve=replace(separate_credit.counterparty_curve,obligor="cp")),
            changed_credit)))
    with pytest.raises(ValueError,match="cover each portfolio netting set exactly"):
        replace(source,derivative_credit=envelope)


def test_pure_holding_book_has_no_legal_counterparty_exposure_and_legacy_run_guard_stays():
    from ingot import run
    req=single_request()
    short=_zero(req,holdings=-1.)
    result=run_mixed_asset_lgm(_mixed(req,(short,),(_holding(),)))
    assert result.derivative_xva is result.derivative_exposure is None
    assert result.envelope_xva is result.envelope_exposure is None
    assert result.envelope_scope is None
    assert result.holding_sleeves["holdings"].q95[0]<0.
    assert result.holding_sleeves["holdings"].q95[-1]==0.
    with pytest.raises(UnsupportedAnalyticsError,match="deterministic pricing only"):
        run(replace(req,portfolio=Portfolio((short,))))


def test_result_receipt_rejects_mutated_source_attribution_and_inconsistent_mark_rows():
    req=single_request()
    bond=_zero(req)
    result=run_mixed_asset_lgm(_mixed(req,(*req.portfolio.trades,bond),(_envelope(),),
        derivative_credit=req.credit,envelope_credit=req.credit))
    assert result.derivative_assignments[0].counterparty=="cp"
    assert result.envelope_assignments[-1].trade_id==bond.trade_id
    assert result.derivative_credit==result.envelope_credit==req.credit
    attr=result.bond_attributions[0]
    for changed in (replace(attr,netting_set="wrong-net"),replace(attr,counterparty="wrong-cp")):
        with pytest.raises(ValueError,match="source-envelope counterparty/netting"):
            replace(result,bond_attributions=(changed,))
    with pytest.raises(ValueError,match="cannot mix counterparties"):
        replace(result,envelope_assignments=(*result.envelope_assignments[:-1],
            replace(result.envelope_assignments[-1],counterparty="wrong-cp")))
    with pytest.raises(ValueError,match="cover each portfolio netting set exactly"):
        replace(result,envelope_assignments=(*result.envelope_assignments[:-1],
            replace(result.envelope_assignments[-1],netting_set="wrong-net")))
    marks=result.bond_marks.marks.array.copy()
    marks[0,0,0]+=1.
    with pytest.raises(ValueError,match="source-envelope raw mark differs"):
        replace(result,bond_marks=replace(result.bond_marks,marks=marks))

    def shifted_mark(exposure):
        raw=exposure.raw_cube.marks.array.copy()
        raw[0,0,0]+=1.
        return replace(exposure,raw_cube=replace(exposure.raw_cube,marks=raw),
                       deflated_cube=replace(exposure.deflated_cube,values=(
                          raw/result.paths.numeraires[result.paths.measure_currency].T[None,:,:])))
    # Both standalone and envelope mark lineage must refer to the same
    # retained raw value, even if the mutation carries matching deflation.
    with pytest.raises(ValueError,match="source-envelope raw mark differs"):
        replace(result,derivative_exposure=shifted_mark(result.derivative_exposure))
    with pytest.raises(ValueError,match="source-envelope raw mark differs"):
        replace(result,envelope_exposure=shifted_mark(result.envelope_exposure))
    # Double deflation, or any inconsistent pathwise numeraire, is not allowed.
    envelope=result.envelope_exposure
    twice=envelope.deflated_cube.values.array / result.paths.numeraires[
        result.paths.measure_currency].T[None,:,:]
    with pytest.raises(ValueError,match="deflated exactly once"):
        replace(result,envelope_exposure=replace(envelope,
            deflated_cube=replace(envelope.deflated_cube,values=twice)))
    credit=result.envelope_credit.netting_sets[0]
    altered=NativeCreditConfiguration((replace(credit,counterparty_curve=replace(
        credit.counterparty_curve,rates=(.07,.07))),))
    with pytest.raises(ValueError,match="recorded static credit"):
        replace(result,envelope_credit=altered)
    with pytest.raises(ValueError):
        result.bond_marks.marks.array[0,0,0]=0.
    with pytest.raises(ValueError):
        result.envelope_exposure.deflated_cube.values.array[0,0,0]=0.


def test_sleeve_receipt_is_bound_to_actual_signed_holding_rows():
    req=single_request()
    result=run_mixed_asset_lgm(_mixed(req,(_zero(req),),(_holding(),)))
    marks=result.bond_marks.marks.array.copy()
    marks[0,0,0]+=5.
    with pytest.raises(ValueError,match="signed sleeve marks differ"):
        replace(result,bond_marks=replace(result.bond_marks,marks=marks))
    sleeve=result.holding_sleeves["holdings"]
    changed=sleeve.signed_marks.array.copy()
    changed[0,0]+=5.
    with pytest.raises(ValueError,match="signed sleeve marks differ"):
        replace(result,holding_sleeves={"holdings":replace(sleeve,signed_marks=changed)})
