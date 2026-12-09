"""Native calibrated mixed-product CSA/MPOR/funding acceptance on a shared model.

The actual raw quote market is independently source-verified separately;
the oracle here recomputes collateral/credit/funding from the path receipt.
Set INGOT_TEN_CCY_COLLATERAL_PATHS=2048 for the documented scale trial.
"""
import os
from dataclasses import replace
from datetime import timedelta
from math import exp, floor
from time import perf_counter
import numpy as np
import QuantLib as ql

from ingot import DatedCurve
from ingot.native_collateral import NativeCsa, NativeCollateralConfiguration, collateral_observation_grid, collateral_xva_from_native_paths
from ingot.collateral.margin_types import CsaTerms
from ingot.collateral.symmetric_types import MporCloseoutHorizon
from ingot.native_ccs_scenarios import run_native_ccs_composition
from examples.native_ten_currency_calibrated_book import calibrated_book
from tests.unit.collateral.test_native_collateral_xva import _independent_ledger

def test_shared_calibrated_market_collateral_and_funding():
    path_count=int(os.environ.get("INGOT_TEN_CCY_COLLATERAL_PATHS","128"))
    source_composition=calibrated_book(paths=path_count)
    r=source_composition.request
    asof=r.context.asof
    ccy=r.context.base_currency
    assert len(r.credit.netting_sets)==2
    defaults=r.scenario.observation_dates
    source=next(c for c in r.market.curves if c.curve_id==r.market_configuration.discount_curves[ccy])
    sourceclock=ql.Actual360() if source.day_count=="A360" else ql.Actual365Fixed()
    qasof=ql.Date.from_date(asof)
    curves=tuple(DatedCurve(f'funding-{role}',ccy,tuple((d,df*exp(-spread*sourceclock.yearFraction(qasof,ql.Date.from_date(d)))) for d,df in source.knots),
                source.day_count,provenance=f"declared {spread} spread to calibrated OIS")
                 for role,spread in (('borrow',.008),('lend',-.004)))
    r=replace(r,market=replace(r.market,curves=r.market.curves+curves))
    # At least one assessment coincides with a call. Other call dates are
    # independent of contractual events, and have actual delayed settlement.
    calls=tuple(sorted(set(defaults[1:-1]) | {asof+timedelta(days=14*i) for i in range(1,(defaults[-1]-asof).days//14+1)}))
    config=NativeCollateralConfiguration(csas=tuple(NativeCsa(
        netting_set=row.netting_set,
        terms=CsaTerms(threshold_received=1000.+500*i,threshold_posted=2500.+250*i,
            minimum_transfer_amount=100.,settlement_lag_days=14 if i%2==0 else 7,
            remuneration_rate=.018+.001*i,currency=ccy,remuneration_spread_pay=.0001,
            remuneration_spread_receive=.0002),
        call_dates=calls,mpor=MporCloseoutHorizon('2W' if i%2==0 else '1W',14 if i%2==0 else 7))
        for i,row in enumerate(r.credit.netting_sets)),
        borrowing_curve_id='funding-borrow',lending_curve_id='funding-lend')
    expanded=replace(r,scenario=replace(r.scenario,observation_dates=collateral_observation_grid(defaults,config)))
    tick=perf_counter()
    comp=replace(source_composition,request=expanded)
    sc,ex,_=run_native_ccs_composition(comp)
    ass=comp.assignments
    assert len(ex.raw_cube.trade_ids)==41
    assert len(sc.rate_states)==10 and len(sc.fx_spots)==9
    assert len(sc.path_ids)==path_count
    assert len(r.market.curves) == 22  # 20 calibrated plus the two funding roles
    result=collateral_xva_from_native_paths(paths=sc,exposure=ex,assignments=ass,
        credit=expanded.credit,request=expanded,config=config,default_dates=defaults)
    grid=ex.raw_cube.dates
    ix=[grid.index(d) for d in defaults]
    nums=sc.numeraires[ccy][ix].T
    dfs=[]
    for curve in (source,*curves):
        qcurve=ql.DiscountCurve([ql.Date.from_date(d) for d,_ in curve.knots],[df for _,df in curve.knots],sourceclock)
        dfs.append(np.array([qcurve.discount(ql.Date.from_date(d)) for d in defaults]))
    ois,borrow,lend=dfs
    for csa,credit in zip(config.csas,r.credit.netting_sets,strict=True):
        net=csa.netting_set
        raw=ex.raw_cube.marks.array[[i for i,n in enumerate(ex.assignments.netting_sets) if n==net]].sum(axis=0)
        settled,pending=_independent_ledger(grid,raw,csa)
        out=result.collateral[net]
        np.testing.assert_allclose(np.array(out.raw_paths.frozen_settled_collateral).T,settled[:,ix],rtol=1e-11,atol=1e-7)
        np.testing.assert_allclose(np.array(out.raw_paths.pending_vm).T,pending[:,ix],rtol=1e-11,atol=1e-7)
        raw_residual=raw[:,ix]-settled[:,ix]
        residual=raw_residual/nums
        rank=floor(r.scenario.pfe_quantile*(path_count-1)+.5)
        independent_pfe=np.maximum(np.sort(raw_residual,axis=0)[rank],0.)
        np.testing.assert_allclose(result.raw_profiles[net].pfe,independent_pfe,
                                   rtol=1e-11,atol=1e-7)
        np.testing.assert_allclose(np.array(out.deflated_exposure).T,residual,rtol=1e-11,atol=1e-7)
        pos,neg=np.maximum(residual,0).mean(axis=0),np.maximum(-residual,0).mean(axis=0)
        cp=np.array([credit.counterparty_curve.survival(d) for d in defaults])
        own=np.array([credit.own_curve.survival(d) for d in defaults])
        cva=(1-credit.counterparty_recovery)*np.sum(pos[1:]*(cp[:-1]-cp[1:]))
        dva=(1-credit.own_recovery)*np.sum(neg[1:]*(own[:-1]-own[1:]))
        fca=np.sum(cp[:-1]*own[:-1]*pos[1:]*(borrow[:-1]/borrow[1:]-ois[:-1]/ois[1:]))
        fba=np.sum(cp[:-1]*own[:-1]*neg[1:]*(lend[:-1]/lend[1:]-ois[:-1]/ois[1:]))
        np.testing.assert_allclose([cva,dva,fca,fba],[result.xva.by_netting_set[net].cva,
            result.xva.by_netting_set[net].dva,result.funding_by_netting_set[net].fca,result.funding_by_netting_set[net].fba],rtol=1e-11,atol=1e-7)
        print(net,"VM",np.max(np.abs(settled[:,ix])),"pending",np.max(np.abs(pending[:,ix])),
              'CVA',cva,'DVA',dva,'FCA',fca,'FBA',fba)
    print('elapsed',perf_counter()-tick,'trades',len(ex.raw_cube.trade_ids),'dates',len(grid),'paths',len(sc.path_ids),
        'unsecured',result.uncollateralized_xva.cva,result.uncollateralized_xva.dva,
        'collateral',result.xva.cva,result.xva.dva,result.fva,'receipt',result.source_receipt)
    assert len(result.source_receipt)==64
    assert all(np.max(np.abs(row.raw_paths.frozen_settled_collateral))>0
               for row in result.collateral.values())
    assert all(np.max(np.abs(row.raw_paths.pending_vm))>0
               for row in result.collateral.values())
    assert result.fva is not None
