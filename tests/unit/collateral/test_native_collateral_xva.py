"""Ten-currency native cash collateral, MPOR and funding acceptance."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp, floor

import numpy as np
import pytest

from ingot import DatedCurve, Portfolio, Swap, SwapLeg, FXForward, MarketInputs, MarketConfiguration, ModelConfiguration, NativeScenarioConfiguration, NativeNettingCredit, NativeCreditConfiguration, ValuationContext, ValuationSettings
from ingot.collateral.margin_types import CsaTerms
from ingot.collateral.symmetric_types import MporCloseoutHorizon
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.native_collateral import NativeCsa, NativeCollateralConfiguration, run_cross_currency_collateral_xva
from ingot.simulation.lgm import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor

ASOF = date(2024, 2, 29)
START = date(2024, 6, 3)
END = date(2026, 6, 3)
HORIZON = date(2029, 6, 3)
CCYS = ("CAD", "USD", "EUR", "GBP", "CHF", "JPY", "AUD", "NZD", "SGD", "HKD")
SPOTS = (1., 1.35, 1.48, 1.75, 1.55, .009, .90, .82, 1., .17)
INDEXES = {"USD":"USD-LIBOR-3M","EUR":"EUR-EURIBOR-3M","GBP":"GBP-LIBOR-3M",
           "CHF":"CHF-LIBOR-3M","JPY":"JPY-LIBOR-3M"}
DATES = (ASOF, date(2024, 9, 3), date(2025, 2, 3), date(2025, 11, 3), date(2026, 7, 3))
FUND_RATES = {"borrow":.026,"lend":.014,"ois":.018}


def _book(paths=128):
    curves, trades, rates, spots, fx, credit = [], [], {}, [], [], []
    for i,(ccy,spot) in enumerate(zip(CCYS,SPOTS)):
        rate, denom = .018+.003*i, 365 if i%2==0 else 360
        curves.append(DatedCurve(f"disc-{ccy}",ccy,((ASOF,1.),(HORIZON,exp(-rate*(HORIZON-ASOF).days/denom))),
                                 "A365F" if denom==365 else "A360"))
        rates[ccy] = LGMParams.constant(.008+.0007*i,.03+.002*i,model_reference_date=ASOF,
                                        model_day_counter="ACT/365F" if denom==365 else "ACT/360")
        net, cp = ("netA","cpA") if i%2==0 else ("netB","cpB")
        args = dict(currency=ccy, notional=2e6/spot,start=START,end=END,calendar="WeekendsOnly",
                    convention="U",term_convention="U",day_count="A365F",tenor="1Y")
        fixed = SwapLeg(payer=True,leg_type="fixed",fixed_rate=.035,**args)
        receive=replace(fixed,payer=False,fixed_rate=.037-.0005*i)
        trades.append(Swap(f"fixed-{ccy}",cp,net,(fixed,receive)))
        if ccy in INDEXES:
            index=INDEXES[ccy]
            curves.append(DatedCurve(f"proj-{index}",ccy,((ASOF,1.),(HORIZON,exp(-(rate+.004)*(HORIZON-ASOF).days/365))),"A365F"))
            floating=SwapLeg(payer=False,leg_type="float",index=index,fixing_days_explicit=False,
                             **(args|{"tenor":"3M"}))
            trades.append(Swap(f"ibor-{ccy}",cp,net,(fixed,floating)))
        if i:
            fx.append(FxLgmFactor(ccy,CCYS[0],(),(.08+.005*i,)))
            spots.append(FxSpotQuote(ccy,CCYS[0],spot,"oriented synthetic",ASOF))
            trades.append(FXForward(f"fx-{ccy}",cp,net,DATES[-2],ccy,1e6/spot,CCYS[0],1e6*(.99+.001*i)))
    for i,(bought,sold) in enumerate((("AUD","NZD"),("SGD","HKD"))):
        trades.append(FXForward(f"cross-{i}","cpA","netA",DATES[-2],
                               bought,1e6/SPOTS[CCYS.index(bought)],
                               sold,1.01e6/SPOTS[CCYS.index(sold)]))
    for role in ("borrow","lend"):
        curves.append(DatedCurve(role,CCYS[0],((ASOF,1.),(HORIZON,exp(-FUND_RATES[role]*(HORIZON-ASOF).days/365))),"A365F"))
    for net,cp,hazard in (("netA","cpA",.024),("netB","cpB",.031)):
        cpcurve=HazardRateNodes(cp,ASOF,"ACT/365F",(ASOF,HORIZON),(hazard,hazard),"error","explicit cp")
        own=HazardRateNodes("own",ASOF,"ACT/365F",(ASOF,HORIZON),(.018,.018),"error","explicit own")
        credit.append(NativeNettingCredit(net,cp,cpcurve,own,.4,.35))
    roles={ccy:f"disc-{ccy}" for ccy in CCYS}
    loading=np.linspace(-.45,.5,19)
    corr=np.outer(loading,loading)+np.diag(1-loading**2)
    return CrossCurrencyLgmRequest(
        context=ValuationContext(ASOF,CCYS[0]), portfolio=Portfolio(tuple(trades)),
        market=MarketInputs(ASOF,tuple(curves),{},"ten-currency explicit source"),
        market_configuration=MarketConfiguration("test",roles,{idx:f"proj-{idx}" for idx in INDEXES.values()}),
        model=ModelConfiguration(rates,roles,CCYS,tuple(fx),tuple(map(tuple,corr)),CCYS[0],"ACT/365F"),
        scenario=NativeScenarioConfiguration(DATES,paths,345,.99),
        credit=NativeCreditConfiguration(tuple(credit)), spots=tuple(spots),
        settings=ValuationSettings(today_fixing="historical"))


def _plan():
    a=NativeCsa(netting_set="netA",
        terms=CsaTerms(10000.,25000.,5000.,14,.025,CCYS[0]),
        call_dates=tuple(sorted({DATES[2], *(ASOF+timedelta(days=28*k) for k in range(1,29))})),
        mpor=MporCloseoutHorizon("2W",14))
    b=NativeCsa(netting_set="netB",
        terms=CsaTerms(45000.,15000.,12000.,7,.018,CCYS[0],.001,.002),
        call_dates=tuple(sorted({DATES[2], *(ASOF+timedelta(days=35*k) for k in range(1,23))})),
        mpor=MporCloseoutHorizon("1W",7),initial_vm=0.)
    return NativeCollateralConfiguration(csas=(a,b),borrowing_curve_id="borrow",lending_curve_id="lend")


def _independent_ledger(dates, marks, csa):
    """Separate vectorised cash ledger, no collateral kernel imports."""
    t=csa.terms
    target=lambda m: np.maximum(m-t.threshold_received,0)-np.maximum(-m-t.threshold_posted,0)
    settled=np.zeros(marks.shape[0])
    if csa.initial_vm is None:
        opening=target(marks[:,0])
        settled=np.where(abs(opening)>=t.minimum_transfer_amount,opening,0.)
    else:
        settled[:]=csa.initial_vm
    pending={}
    settled_out,pending_out=[],[]
    for j,day in enumerate(dates):
        if j:
            annual=t.remuneration_rate-np.where(settled>=0,t.remuneration_spread_receive,t.remuneration_spread_pay)
            settled*=np.power(1+annual/365,(day-dates[j-1]).days)
        settled+=pending.pop(day,0.)
        if day in csa.call_dates:
            needed=target(marks[:,j])-settled-sum(pending.values(),start=np.zeros_like(settled))
            transfer=np.where(abs(needed)>=t.minimum_transfer_amount,needed,0.)
            due=day+timedelta(days=t.settlement_lag_days)
            if day==due:
                settled+=transfer
            else:
                pending[due]=pending.get(due,0.)+transfer
        settled_out.append(settled.copy())
        pending_out.append(sum(pending.values(),start=np.zeros_like(settled)))
    return np.array(settled_out).T,np.array(pending_out).T


@pytest.mark.parametrize("path_count",[128,2048])
def test_ten_currency_cash_csa_mpor_funding_independent_reconstruction(path_count):
    req,plan=_book(paths=path_count),_plan()
    paths,exposure,baseline,result=run_cross_currency_collateral_xva(req,plan)
    assert len(paths.fx_spots)==9 and len(req.model.currencies)==10
    assert len(exposure.raw_cube.trade_ids)==26
    grid=exposure.raw_cube.dates
    ix=[grid.index(d) for d in DATES]
    nums=paths.numeraires[CCYS[0]][ix].T
    for csa,credit in zip(plan.csas,req.credit.netting_sets):
        net=csa.netting_set
        selected=[i for i,n in enumerate(exposure.assignments.netting_sets) if n==net]
        raw=exposure.raw_cube.marks.array[selected].sum(axis=0)
        settled,pending=_independent_ledger(grid,raw,csa)
        collateral=result.collateral[net]
        np.testing.assert_allclose(np.array(collateral.raw_paths.frozen_settled_collateral).T,settled[:,ix],atol=1e-7)
        np.testing.assert_allclose(np.array(collateral.raw_paths.pending_vm).T,pending[:,ix],atol=1e-7)
        residual=raw[:,ix]-settled[:,ix]
        deflated=residual/nums
        np.testing.assert_allclose(np.array(collateral.deflated_exposure).T,deflated,atol=1e-7)
        assert collateral.raw_paths.closeout_dates==tuple(d+timedelta(days=csa.mpor.calendar_days) for d in DATES)
        assert np.max(np.abs(settled))>1e4
        assert np.max(np.abs(pending))>1e4
        pos,neg=np.maximum(deflated,0).mean(axis=0),np.maximum(-deflated,0).mean(axis=0)
        pfe=np.maximum(np.sort(residual,axis=0)[floor(.99*(residual.shape[0]-1)+.5)],0)
        np.testing.assert_allclose(result.raw_profiles[net].pfe,pfe,atol=1e-7)
        cp=np.array([credit.counterparty_curve.survival(d) for d in DATES])
        own=np.array([credit.own_curve.survival(d) for d in DATES])
        assert result.xva.by_netting_set[net].cva==pytest.approx(.6*np.sum(pos[1:]*(cp[:-1]-cp[1:])),abs=1e-7)
        assert baseline.by_netting_set[net].cva==pytest.approx(.6*np.sum(np.maximum(raw[:,ix]/nums,0.).mean(axis=0)[1:]*(cp[:-1]-cp[1:])),abs=1e-7)
        assert result.xva.by_netting_set[net].dva==pytest.approx(.65*np.sum(neg[1:]*(own[:-1]-own[1:])),abs=1e-7)
        dt=np.diff([(date-ASOF).days/365 for date in DATES])
        fca=np.sum(cp[:-1]*own[:-1]*pos[1:]*(np.exp(.026*dt)-np.exp(.018*dt)))
        fba=np.sum(cp[:-1]*own[:-1]*neg[1:]*(np.exp(.014*dt)-np.exp(.018*dt)))
        f=result.funding_by_netting_set[net]
        assert f.fca==pytest.approx(fca,abs=1e-7)
        assert f.fba==pytest.approx(fba,abs=1e-7)
        assert f.fva==pytest.approx(fca+fba,abs=1e-7)
        assert result.funding_curve_sources["borrow"]==next(c for c in req.market.curves if c.curve_id=="borrow").resolve(ASOF).source_identity
    assert result.fva==pytest.approx(sum(f.fva for f in result.funding_by_netting_set.values()))
    assert result.xva.cva > 0 and result.xva != baseline
    assert len(result.source_receipt)==64
    assert len(paths.path_ids)==path_count
    assert all(np.max(np.abs(c.raw_paths.pending_vm))>1e4 for c in result.collateral.values())
    from ingot.native_collateral import collateral_xva_from_native_paths
    from ingot.exposure.native import CounterpartyMarkAssignment
    assignments=tuple(CounterpartyMarkAssignment(trade_id=t.trade_id,netting_set=t.netting_set,counterparty=t.counterparty) for t in req.portfolio.trades)
    altered=replace(req,market=replace(req.market,curves=tuple(
        replace(c,knots=((ASOF,1.),(HORIZON,.87))) if c.curve_id=="disc-CAD" else c for c in req.market.curves)))
    with pytest.raises(ValueError,match="OIS curve differs"):
        collateral_xva_from_native_paths(paths=paths,exposure=exposure,assignments=assignments,
            credit=req.credit,request=altered,config=plan,default_dates=DATES)


def test_native_collateral_fail_closed_before_unmatched_legal_or_currency_scope():
    req,plan=_book(paths=8),_plan()
    bad=replace(plan,csas=(replace(plan.csas[0],netting_set="unknown"),))
    with pytest.raises(ValueError,match="existing legal"):
        run_cross_currency_collateral_xva(req,bad)
    bad=replace(plan,csas=(replace(plan.csas[0],terms=replace(plan.csas[0].terms,currency="USD")),))
    with pytest.raises(ValueError,match="same-reporting-currency"):
        run_cross_currency_collateral_xva(req,bad)
    with pytest.raises(ValueError,match="both borrowing and lending"):
        replace(plan,borrowing_curve_id=None)
