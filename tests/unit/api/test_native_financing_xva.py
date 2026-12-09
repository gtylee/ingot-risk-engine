"""Contractual mixed financing scope, common paths, receipt and legal netting checks."""
from dataclasses import replace
from datetime import date
from math import floor

import numpy as np
import pytest

from ingot import (
    BondForwardContract, BondRepoContract, BondExposureAttribution,
    FinancingExposureAttribution, CrossProductNettingAttestation,
    MixedAssetLgmRequest, NativeCreditConfiguration, Portfolio, ScheduleTerms,
    run_mixed_asset_lgm,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.native_cross_currency import run_cross_currency_lgm
from ingot.products.bond_forward import price_bond_forward
from ingot.products.bond_repo import price_bond_repo
from tests.unit.api.test_native_mixed_bond_xva import _zero, _holding, _envelope
from tests.unit.numerical.test_lgm_cross_currency_aad import cross_request
from tests.unit.numerical.test_lgm_xva_aad import ASOF


def _financing_attribution(trade, *, net="net", cp="cp", agreement=None, position=None, delayed=False):
    basis = ("forward_cash_payoff" if isinstance(trade, BondForwardContract) else
             "repo_cash_plus_security_ore_termination" if trade.include_security_leg else
             "repo_cash_only_unsecured")
    return FinancingExposureAttribution(trade_id=trade.trade_id, counterparty=cp, netting_set=net,
        agreement_id=agreement or trade.trade_id + "-agreement", provenance="explicit test agreement",
        closeout_basis=basis, security_position_id=position, allow_frozen_cash_receivable=delayed)


def _attest(*agreements):
    return CrossProductNettingAttestation(netting_set="net", counterparty="cp",
        financing_agreement_ids=agreements, provenance="test-only explicit cross-product scope")


def _cash_terms(*, currency, index=None):
    calendar = "US" if currency == "USD" else "UK"
    return ScheduleTerms(start=date(2024,1,3), end=date(2025,6,4), tenor="3M",
        calendar=calendar, convention="MF", term_convention="MF", rule="Forward",
        end_of_month=False, payment_lag=0, payment_calendar=calendar,
        payment_convention="MF", coupon_day_count="A365F", notional=350_000.,
        payer=True, fixed_rate=.033 if index is None else None, index_name=index)


def _build(*, with_envelope=True):
    base = cross_request(paths=64)
    ccy = base.context.base_currency
    foreign = base.model.currencies[-1]
    discount_ids = base.model.model_discount_curves
    # Deliberately distinct physical security / income / payoff curves
    # share the existing local LGM currency factors, not new random paths.
    extra = []
    for code in base.model.currencies:
        source = next(c for c in base.market.curves if c.curve_id == discount_ids[code])
        for suffix, factor in (("security", .997), ("income", .989), ("payoff", 1.003)):
            extra.append(replace(source, curve_id=f"{code}-{suffix}",
                knots=tuple((d, df if d == ASOF else df*factor) for d,df in source.knots)))
    base = replace(base, market=replace(base.market, curves=base.market.curves + tuple(extra)))

    foreign_bond = replace(_zero(base, trade_id="nested-forward-security", holdings=.6),
        security_id="foreign-fixed-security",
        reference_curve_id=f"{foreign}-security", income_curve_id=f"{foreign}-income",
        maturity_date=date(2027,8,4), settlement_days=0)
    forward = BondForwardContract(trade_id="bond-forward", bond=foreign_bond,
        forward_maturity=date(2024,10,2), settlement_type="Cash", strike=96.5,
        strike_unit="per100", price_basis="dirty", long_in_forward=True,
        discount_curve_id=f"{foreign}-payoff", cash_settlement_date=date(2024,10,16),
        compensation_amount=99., compensation_date=date(2024,6,4))
    same_day = replace(forward, trade_id="bond-forward-same-day", cash_settlement_date=forward.forward_maturity,
        long_in_forward=False, compensation_amount=0., compensation_date=None)
    cash_repo = BondRepoContract(trade_id="cash-repo", bond=foreign_bond,
        cash_leg=_cash_terms(currency=foreign), include_security_leg=False)
    retained = replace(_zero(base, trade_id="nested-repo-security", holdings=.5, foreign=False),
        security_id="long-repo-security",
        reference_curve_id=f"{ccy}-security", income_curve_id=f"{ccy}-income",
        maturity_date=date(2027,9,6))
    secured_repo = BondRepoContract(trade_id="included-repo", bond=retained,
        cash_leg=replace(_cash_terms(currency=ccy), notional=450_000.), include_security_leg=True)
    # Independently held security with an explicitly identified lot.
    holding = replace(retained, trade_id="separate-holding", security_id="ordinary-held-security", holdings=.1,
        reference_curve_id=discount_ids[ccy],
        maturity_date=date(2025,8,4), income_curve_id=None)
    holding_attribution = replace(_holding(holding.trade_id), security_position_id="inventory-lot-2")
    envelope = replace(holding, trade_id="envelope", security_id="hypothetical-envelope-security", holdings=-.2)
    envelope_attribution = replace(_envelope(envelope.trade_id, cp="source-cp",net="source-net"),
                                   security_position_id="inventory-lot-3")

    base_credit = base.credit.netting_sets[0]
    repo_credit = replace(base_credit, netting_set="repo-net", counterparty="repo-cp",
        counterparty_curve=replace(base_credit.counterparty_curve, obligor="repo-cp"))
    source_credit = replace(base_credit, netting_set="source-net", counterparty="source-cp",
        counterparty_curve=replace(base_credit.counterparty_curve, obligor="source-cp"))
    financing = (
        _financing_attribution(forward, agreement="fwd",delayed=True),
        _financing_attribution(same_day, agreement="fwd"),
        _financing_attribution(cash_repo, agreement="cash-financing"),
        _financing_attribution(secured_repo, net="repo-net", cp="repo-cp",
                              agreement="repo-termination", position="inventory-lot-1"),
    )
    portfolio = (*base.portfolio.trades, holding, forward, same_day, cash_repo, secured_repo)
    attributions = (holding_attribution,)
    envelope_credit = None
    if with_envelope:
        portfolio += (envelope,)
        attributions += (envelope_attribution,)
        envelope_credit = NativeCreditConfiguration((base_credit,repo_credit,source_credit))
    req = MixedAssetLgmRequest(context=base.context, portfolio=Portfolio(portfolio),
        market=base.market, market_configuration=base.market_configuration, model=base.model,
        scenario=base.scenario, spots=base.spots, settings=base.settings,
        derivative_credit=base.credit, bond_attributions=attributions,
        financing_attributions=financing, contractual_credit=NativeCreditConfiguration((base_credit,repo_credit)),
        cross_product_netting_attestations=(_attest("cash-financing","fwd"),),
        envelope_credit=envelope_credit)
    return base, req


def _hand(exposure, xva, credit, q):
    raw = exposure.raw_cube.marks.array
    deflated = exposure.deflated_cube.values.array
    npaths = raw.shape[1]
    rank = floor(q*(npaths-1)+.5)
    for row in credit.netting_sets:
        indices = [i for i,n in enumerate(exposure.assignments.netting_sets) if n==row.netting_set]
        for cube, profiles in ((raw,exposure.profiles),(deflated,exposure.deflated_profiles)):
            net = np.sum(cube[indices], axis=0)
            pos = np.mean(np.maximum(net,0.),axis=0)
            neg = np.mean(np.maximum(-net,0.),axis=0)
            pfe = np.maximum(np.sort(net,axis=0)[rank],0.)
            actual = profiles[row.netting_set]
            for values, expected in ((actual.epe,pos),(actual.ene,neg),(actual.pfe,pfe)):
                np.testing.assert_allclose(values,expected,rtol=1e-12,atol=2e-7)
        cp = np.asarray([row.counterparty_curve.survival(d) for d in exposure.raw_cube.dates])
        own = np.asarray([row.own_curve.survival(d) for d in exposure.raw_cube.dates])
        assert xva.by_netting_set[row.netting_set].cva==pytest.approx(
            (1-row.counterparty_recovery)*np.sum(pos[1:]*(cp[:-1]-cp[1:])),rel=1e-12,abs=1e-8)
        assert xva.by_netting_set[row.netting_set].dva==pytest.approx(
            (1-row.own_recovery)*np.sum(neg[1:]*(own[:-1]-own[1:])),rel=1e-12,abs=1e-8)


def test_mixed_financing_same_grid_old_derivatives_and_combined_xva_receipts():
    base, request = _build()
    result = run_mixed_asset_lgm(request)
    paths = result.paths
    dates = paths.grid.calendar_dates
    assert result.derivative_exposure.raw_cube.trade_ids == tuple(t.trade_id for t in base.portfolio.trades)
    assert result.financing_marks.trade_ids == ("bond-forward","bond-forward-same-day","cash-repo","included-repo")
    assert result.contractual_exposure.raw_cube.trade_ids == tuple(
        t.trade_id for t in request.portfolio.trades if t.trade_id not in {"separate-holding","envelope"})
    assert result.contractual_scope == "explicit_uncollateralized_contractual_netting_selected_financing_mark_bases"
    assert result.envelope_scope == "ore_source_envelope_validation_not_contractual_counterparty_xva"
    assert result.envelope_exposure.raw_cube.trade_ids == (*result.contractual_exposure.raw_cube.trade_ids,"envelope")
    assert "separate-holding" not in result.envelope_exposure.raw_cube.trade_ids
    assert result.holding_sleeves["holdings"].trade_ids == ("separate-holding",)
    # Long security cashflows are curve queries, not new future Sobol dates.
    assert date(2027,8,4) not in dates and date(2027,9,6) not in dates
    assert date(2024,10,2) in dates and date(2024,10,16) in dates and date(2024,6,4) in dates
    # Keep the original derivatives' random-state dates exactly the same.
    frozen = replace(base, scenario=replace(base.scenario, observation_dates=dates))
    ordinary, exposure, xva = run_cross_currency_lgm(frozen)
    for code in paths.rate_states:
        np.testing.assert_array_equal(ordinary.rate_states[code],paths.rate_states[code])
    for pair in paths.fx_spots:
        np.testing.assert_array_equal(ordinary.fx_spots[pair],paths.fx_spots[pair])
    np.testing.assert_array_equal(exposure.raw_cube.marks.array,result.derivative_exposure.raw_cube.marks.array)
    assert xva == result.derivative_xva
    for ex, xv, credit in ((result.derivative_exposure,result.derivative_xva,request.derivative_credit),
            (result.contractual_exposure,result.contractual_xva,request.contractual_credit),
            (result.envelope_exposure,result.envelope_xva,request.envelope_credit)):
        np.testing.assert_array_equal(ex.deflated_cube.values.array,
            ex.raw_cube.marks.array/paths.numeraires[paths.measure_currency].T[None,:,:])
        _hand(ex,xv,credit,request.scenario.pfe_quantile)

    # Same-day payoff is a separately realized amount, not residual exposure.
    fwd = result.forward_payoff_receipts["bond-forward"]
    immediate = result.forward_payoff_receipts["bond-forward-same-day"]
    assert fwd.frozen_cash_receivable and fwd.fixing_date<fwd.payment_date
    assert immediate.fixing_date==immediate.payment_date and not immediate.frozen_cash_receivable
    assert np.any(immediate.signed_local_amount != 0)
    raw = result.financing_marks.marks.array
    assert np.any(raw[0,:,dates.index(fwd.fixing_date)]!=0.)
    assert np.all(raw[0,:,dates.index(fwd.payment_date):]==0.)
    assert np.all(raw[1,:,dates.index(immediate.fixing_date):]==0.)
    # Cash-only and include-security are visibly different financing models.
    cash = result.repo_mark_receipts["cash-repo"]
    included = result.repo_mark_receipts["included-repo"]
    assert cash.mark_basis=="cash_only" and np.all(cash.security_local_marks.array==0.)
    assert included.mark_basis=="ore_include_security_leg"
    assert np.any(included.security_local_marks.array!=0.)
    for row, receipt in ((2,cash),(3,included)):
        assert np.all(raw[row,:,dates.index(receipt.repayment_date):]==0.)
        local=receipt.cash_local_marks.array+receipt.security_local_marks.array
        expected=local if receipt.currency==paths.base_currency else local*paths.fx_spots[
            receipt.currency+paths.base_currency]
        np.testing.assert_array_equal(raw[row],expected.T)
    # The deterministic benchmark is independent of the path event assembly.
    contracts={trade.trade_id:trade for trade in request.financing_trades}
    for key in ("bond-forward","bond-forward-same-day"):
        trade=contracts[key]
        exact=price_bond_forward(contract=trade,market=request.market,
            projection_curve_ids={},use_at_par_coupons_trades=False)
        assert raw[result.financing_marks.trade_ids.index(key),0,0]==pytest.approx(
            exact.signed_npv*base.spots[0].rate,rel=1e-12,abs=1e-7)
    for key in ("cash-repo", "included-repo"):
        trade=contracts[key]
        exact=price_bond_repo(contract=trade,market=request.market,
            bond_projection_curve_ids={},use_at_par_coupons_trades=False)
        fx=1. if trade.currency==paths.base_currency else base.spots[0].rate
        assert raw[result.financing_marks.trade_ids.index(key),0,0]==pytest.approx(
            exact.signed_npv*fx,rel=1e-12,abs=1e-7)


def test_combined_financing_zero_hazards_and_no_extra_holding_xva():
    _, request = _build(with_envelope=False)
    base = run_mixed_asset_lgm(request)
    def zero(config):
        return NativeCreditConfiguration(tuple(replace(row,
            counterparty_curve=replace(row.counterparty_curve,rates=(0.,0.)),
            own_curve=replace(row.own_curve,rates=(0.,0.))) for row in config.netting_sets))
    result = run_mixed_asset_lgm(replace(request, derivative_credit=zero(request.derivative_credit),
        contractual_credit=zero(request.contractual_credit)))
    assert result.derivative_xva.cva==result.derivative_xva.dva==0.
    assert result.contractual_xva.cva==result.contractual_xva.dva==0.
    np.testing.assert_array_equal(result.financing_marks.marks.array,base.financing_marks.marks.array)
    assert result.envelope_xva is None
    bumped=replace(request,portfolio=Portfolio(tuple(replace(t,holdings=80.) if
        t.trade_id=="separate-holding" else t for t in request.portfolio.trades)))
    changed=run_mixed_asset_lgm(bumped)
    assert changed.paths.identity==base.paths.identity
    assert changed.derivative_xva==base.derivative_xva
    assert changed.contractual_xva==base.contractual_xva


def test_financing_scope_validation_lots_and_legal_attestation_before_paths():
    _, req=_build()
    row=req.financing_attributions[-1]
    with pytest.raises(ValueError,match="one explicit financing attribution"):
        replace(req,financing_attributions=req.financing_attributions[:-1])
    with pytest.raises(ValueError,match="lot IDs"):
        replace(req,bond_attributions=(replace(req.bond_attributions[0],security_position_id=None),
            req.bond_attributions[1]))
    with pytest.raises(ValueError,match="duplicate retained security"):
        replace(req,bond_attributions=(replace(req.bond_attributions[0],
            security_position_id=row.security_position_id),req.bond_attributions[1]))
    with pytest.raises(ValueError,match="include_security_leg"):
        replace(req,financing_attributions=(*req.financing_attributions[:-1],
            replace(row,closeout_basis="repo_cash_only_unsecured",security_position_id=None)))
    with pytest.raises(ValueError,match="cross-product netting attestation"):
        replace(req,cross_product_netting_attestations=())
    with pytest.raises(ValueError,match="cross-product netting attestation"):
        replace(req,cross_product_netting_attestations=(_attest("fwd"),))
    with pytest.raises(ValueError,match="static netting-set credit"):
        replace(req,contractual_credit=None)
    with pytest.raises(ValueError,match="cover each portfolio netting set"):
        replace(req,contractual_credit=req.derivative_credit)
    first=req.contractual_credit.netting_sets[0]
    with pytest.raises(ValueError,match="preserve selected derivative net"):
        replace(req,contractual_credit=NativeCreditConfiguration((
            replace(first,counterparty_recovery=.1),req.contractual_credit.netting_sets[1])))
    # A declared same issue may be held in different lots, but no repo
    # can silently add a second copy of a retained security position.
    another=replace(req.financing_trades[-1],trade_id="another-repo")
    with pytest.raises(ValueError,match="duplicate retained security"):
        replace(req,portfolio=Portfolio((*req.portfolio.trades,another)),
            financing_attributions=(*req.financing_attributions,replace(row,trade_id=another.trade_id)))
    with pytest.raises(UnsupportedAnalyticsError,match="frozen receivable"):
        run_mixed_asset_lgm(replace(req,financing_attributions=(
            replace(req.financing_attributions[0],allow_frozen_cash_receivable=False),
            *req.financing_attributions[1:])))


def test_indexed_cash_only_repo_is_an_outer_obligation_no_security_reference_needed():
    """Actual indexed cash flows and explicit history, without an unpriced security role."""
    from ingot.cashflows.schedules import compile_schedule
    base=cross_request(paths=32)
    foreign=base.model.currencies[-1]
    index=next(i for i in base.market_configuration.projection_curves if i.startswith(foreign+"-"))
    terms=_cash_terms(currency=foreign,index=index)
    # A long underlying maturity and absent security role must not extend
    # the cash-only repo's required forecast/discount horizon.
    bond=replace(_zero(base,trade_id="no-inner-mark"),
        reference_curve_id="not-used-security-curve",
        income_curve_id=base.model.model_discount_curves[foreign],
        maturity_date=date(2029,8,8))
    repo=BondRepoContract(trade_id="indexed-repo",bond=bond,cash_leg=terms,include_security_leg=False)
    history={(index,coupon.index_dates.fixing_date):.038 for coupon in compile_schedule(terms)
             if coupon.index_dates.fixing_date<=ASOF and coupon.payment_date>ASOF}
    req=MixedAssetLgmRequest(context=base.context,portfolio=Portfolio((repo,)),
        market=replace(base.market,fixings=history),market_configuration=base.market_configuration,
        model=base.model,scenario=base.scenario,spots=base.spots,bond_attributions=(),
        derivative_credit=None,financing_attributions=(_financing_attribution(repo),),
        contractual_credit=base.credit)
    result=run_mixed_asset_lgm(req)
    assert result.derivative_exposure is result.derivative_xva is None
    assert result.bond_marks is None and not result.holding_sleeves
    assert result.financing_marks.trade_ids==("indexed-repo",)
    assert result.contractual_exposure.raw_cube.trade_ids==("indexed-repo",)
    assert "not-used-security-curve" not in result.paths.curve_fingerprints
    assert bond.maturity_date not in result.paths.grid.calendar_dates
    actual=result.repo_mark_receipts["indexed-repo"]
    assert np.all(actual.security_local_marks.array==0.)
    assert np.any(actual.cash_local_marks.array[:result.paths.grid.calendar_dates.index(actual.repayment_date)]<0.)
    for row in compile_schedule(terms):
        if row.payment_date>ASOF:
            assert row.payment_date in result.paths.grid.calendar_dates
            if row.index_dates.fixing_date>ASOF:
                assert row.index_dates.fixing_date in result.paths.grid.calendar_dates
    _hand(result.contractual_exposure,result.contractual_xva,req.contractual_credit,req.scenario.pfe_quantile)
    with pytest.raises(ValueError,match="missing historical"):
        run_mixed_asset_lgm(replace(req,market=replace(req.market,fixings={})))


def test_financing_receipts_reject_mismatched_attribution_marks_and_attestations():
    _, request=_build()
    result=run_mixed_asset_lgm(request)
    row=result.financing_attributions[-1]
    with pytest.raises(ValueError,match="contractual counterparty/netting"):
        replace(result,financing_attributions=(*result.financing_attributions[:-1],
            replace(row,counterparty="wrong-cp")))
    with pytest.raises(ValueError,match="cross-product netting attestation"):
        replace(result,cross_product_netting_attestations=())
    changed=result.financing_marks.marks.array.copy()
    changed[0,0,0]+=25.
    with pytest.raises(ValueError,match="contractual raw mark differs"):
        replace(result,financing_marks=replace(result.financing_marks,marks=changed))
    receipts=dict(result.repo_mark_receipts)
    key="included-repo"
    marks=receipts[key].security_local_marks.array.copy()
    marks[0,0]+=50.
    receipts[key]=replace(receipts[key],security_local_marks=marks)
    with pytest.raises(ValueError,match="signed components and once-applied FX"):
        replace(result,repo_mark_receipts=receipts)
    with pytest.raises(ValueError):
        result.repo_mark_receipts[key].cash_local_marks.array[0,0]=0.
    with pytest.raises(ValueError):
        result.forward_payoff_receipts["bond-forward"].signed_local_amount[0]=0.


def test_actual_same_issue_separate_security_lots_are_allowed():
    _, request=_build(with_envelope=False)
    # Truly identical issue, currency, maturity, face and reference terms.
    # Different independently identified holdings of it are legitimate.
    holding=request.bonds[0]
    repo=request.financing_trades[-1]
    same_issue=replace(repo,bond=replace(holding,trade_id="nested-same-issue",
        holdings=repo.bond.holdings,income_curve_id=repo.bond.income_curve_id))
    changed=replace(request,portfolio=Portfolio(tuple(
        same_issue if trade.trade_id==repo.trade_id else trade for trade in request.portfolio.trades)))
    result=run_mixed_asset_lgm(changed)
    assert result.bond_marks.trade_ids==(holding.trade_id,)
    assert same_issue.bond.security_id==holding.security_id
    assert same_issue.bond.maturity_date==holding.maturity_date
    assert same_issue.trade_id in result.financing_marks.trade_ids
    assert same_issue.bond.trade_id not in result.financing_marks.trade_ids


def test_realized_forward_receipt_amount_cannot_change_without_actual_mark_and_plan_evidence():
    from ingot.scenario_pricing.lgm_bond_forward_paths import ForwardRealisedPayoff
    _, request=_build()
    result=run_mixed_asset_lgm(request)
    receipts=dict(result.forward_payoff_receipts)
    paths=result.paths
    dates=paths.grid.calendar_dates
    assert set(result.forward_payoff_receipt_digests)==set(receipts)

    def altered(receipt, **changes):
        fields=dict(trade_id=receipt.trade_id,currency=receipt.currency,
            fixing_date=receipt.fixing_date,payment_date=receipt.payment_date,identity=receipt.identity,
            signed_local_amount=receipt.signed_local_amount,settlement_type=receipt.settlement_type,
            frozen_cash_receivable=receipt.frozen_cash_receivable,
            compensation_date=receipt.compensation_date,compensation_amount=receipt.compensation_amount,
            payoff_discount_curve_id=receipt.payoff_discount_curve_id,
            payoff_discount_curve_fingerprint=receipt.payoff_discount_curve_fingerprint,
            frozen_discount_dates=receipt.frozen_discount_dates,
            frozen_discount_factors=receipt.frozen_discount_factors,
            plan_fingerprint=receipt.plan_fingerprint)
        return ForwardRealisedPayoff(**(fields|changes))

    lagged=receipts["bond-forward"]
    immediate=receipts["bond-forward-same-day"]
    fixing,payment=dates.index(lagged.fixing_date),dates.index(lagged.payment_date)
    assert lagged.frozen_discount_dates==dates[fixing:payment]
    assert immediate.frozen_discount_dates==()
    expected=lagged.signed_local_amount[None,:]*lagged.frozen_discount_factors
    expected*=paths.fx_spots[lagged.currency+paths.base_currency][fixing:payment]
    actual=result.financing_marks.marks.array[0].T
    np.testing.assert_array_equal(actual[fixing:payment],expected)
    with pytest.raises(ValueError,match="frozen payoff differs"):
        replace(result,forward_payoff_receipts=receipts|{"bond-forward":altered(
            lagged,signed_local_amount=lagged.signed_local_amount+100.)})
    with pytest.raises(ValueError,match="frozen payoff differs"):
        replace(result,forward_payoff_receipts=receipts|{"bond-forward":altered(
            lagged,frozen_discount_factors=lagged.frozen_discount_factors*1.01)})
    with pytest.raises(ValueError,match="selected local curve role"):
        replace(result,forward_payoff_receipts=receipts|{"bond-forward":altered(
            lagged,payoff_discount_curve_fingerprint="0"*64)})
    # Immediate ex-payment marks are zero; their actual nonzero realized
    # amount is bound by independently retained plan+receipt evidence.
    with pytest.raises(ValueError,match="receipt digest differs"):
        replace(result,forward_payoff_receipts=receipts|{"bond-forward-same-day":altered(
            immediate,signed_local_amount=immediate.signed_local_amount+100.)})
    with pytest.raises(ValueError):
        lagged.frozen_discount_factors[0,0]=0.
    with pytest.raises(TypeError):
        result.forward_payoff_receipt_digests["bond-forward"]="forged-digest"


def test_mixed_financing_custom_registry_and_embedded_coupon_overrides_fail_closed():
    from ingot import IndexOverrideSpec, IndexConventionRegistry, BondCouponLeg
    base, request = _build()
    index=base.portfolio.trades[1].legs[1].index
    currency=base.portfolio.trades[1].legs[1].currency
    spec=IndexOverrideSpec(index,"US-SET","A365F",1,"P",False)
    registry=IndexConventionRegistry({index:spec})
    with pytest.raises(UnsupportedAnalyticsError,match="configured index registry"):
        replace(request,market=replace(request.market,index_conventions=registry))
    repo=next(t for t in request.financing_trades if isinstance(t,BondRepoContract)
              and t.currency==currency)
    terms=replace(repo.cash_leg,fixed_rate=None,index_name=index,index_override=spec)
    with pytest.raises(UnsupportedAnalyticsError,match="bond repo does not yet support configured"):
        replace(repo,cash_leg=terms)
    with pytest.raises(UnsupportedAnalyticsError,match="cash bond coupons do not yet support configured"):
        BondCouponLeg(terms)
