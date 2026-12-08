"""Native source Symmetric CSA report values, including marginal allocation."""
from __future__ import annotations

from dataclasses import replace
from collections.abc import Mapping
from datetime import date
import numpy as np
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_funding import resolve_funding_views, funding_adjustments
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import build_ore_mpor_remuneration_fixing_ledger
from ingot.adapters.scenario_inputs.ore_mpor_xva import build_ore_mpor_predecessor_xva
from ingot.conventions.daycounts import year_fraction
from ingot.exposure.kernels import NettingAssignments, CreditInputs, aggregate_exposures, compute_cva_dva
from ingot.errors import UnsupportedInputError
from ingot.reports.exposure import rows_from_deflated_profile, render_netting_exposure, render_trade_exposure
from ingot.reports.schema import csv_report
from ingot.reports.xva import XvaRow, XVA_FIELDS, TRADE_ABSENT, render_xva


def _published(profile):
    return replace(profile,epe=tuple(float(np.float32(v)) for v in profile.epe),
                   ene=tuple(float(np.float32(v)) for v in profile.ene))


def marginal_exposures(stored_trades: np.ndarray, signed_net: np.ndarray, balances: np.ndarray,
                       *, limit: float) -> tuple[np.ndarray,np.ndarray]:
    """Native signed allocated EPE/ENE [trade,date], zero as-of allocation.

    Inactive/zero settled VM uses the trade's own stored NPV; otherwise native
    allocates net exposure by trade contribution, with the explicit absolute
    net NPV limit switching to equal allocation. Signed contributions are
    retained (the net positive/negative exposure, not each trade, gates sign).
    """
    values=np.asarray(stored_trades,dtype=float)
    net=np.asarray(signed_net,dtype=float)
    coll=np.asarray(balances,dtype=float)
    if (values.ndim!=3 or values.shape[1:]!=net.shape or net.shape!=coll.shape
            or values.shape[0]<1 or not np.isfinite(values).all() or not np.isfinite(net).all()
            or not np.isfinite(coll).all() or not np.isfinite(limit) or limit<0):
        raise ValueError('invalid native marginal allocation input')
    default=values.sum(axis=0)
    if not np.allclose(net[:,1:],(default-coll)[:,1:],rtol=0,atol=1e-9):
        raise ValueError('marginal net exposure must equal stored marks minus settled collateral')
    active=coll!=0.0
    equal=active & (np.abs(default)<=limit)
    pro_rata=active & ~equal
    ratio=np.divide(net,default,out=np.zeros_like(net),where=pro_rata)
    allocation=np.where(equal[None,:,:],net[None,:,:]/len(values),
                        np.where(pro_rata[None,:,:],values*ratio[None,:,:],values))
    positive=np.where(net[None,:,:]>0.,allocation,0.).mean(axis=1).astype(np.float32)
    negative=np.where(net[None,:,:]<=0.,-allocation,0.).mean(axis=1).astype(np.float32)
    positive[:,0]=negative[:,0]=0.
    return positive,negative


def _collateral_reports(run, net, dates, balances, numeraires, params, active):
    if params.get('cvaSensi','N')!='N':
        raise UnsupportedInputError('active CVA sensitivity is unsupported by the source MPOR report')
    cv=np.zeros(len(dates)-1); fl=cv.copy()
    if active:
        terms=run.request.netting_set(net)
        ledger=build_ore_mpor_remuneration_fixing_ledger(run,netting_set_id=net)
        rates=np.asarray(ledger.rates,dtype=float).T[:,1:]
        bal=balances[:,1:]
        spread=np.where(bal>=0.,terms.remuneration_spread_receive,terms.remuneration_spread_pay)
        dcf=np.asarray([year_fraction(ledger.index_day_counter,a,b) for a,b in zip(dates,dates[1:])])
        cv=np.mean(-bal*spread*dcf[None,:]/numeraires[:,1:],axis=0)
        fl=np.mean(-bal*np.maximum(-(rates-spread),0.)*dcf[None,:]/numeraires[:,1:],axis=0)
    expected=balances[:,1:].mean(axis=0)
    csv_rows=[(net,'#N/A','#N/A','#N/A','#N/A',f'{sum(cv):.4f}','#N/A',f'{sum(fl):.4f}')]
    for i,day in enumerate(dates[1:]):
        csv_rows.append((net,day.isoformat(),f'{year_fraction("ACT/ACT",dates[0],day):.4f}',
                         f'{expected[i]:.4f}',f'{cv[i]:.4f}',f'{sum(cv[:i+1]):.4f}',
                         f'{fl[i]:.4f}',f'{sum(fl[:i+1]):.4f}'))
    return {'COLVA':float(sum(cv)),'CollateralFloor':float(sum(fl))}, {
        f'colva_nettingset_{net}.csv':csv_report(('NettingSet','Date','Time','CollateralBalance',
            'COLVA Increment','COLVA','CollateralFloor Increment','CollateralFloor'),csv_rows),
        f'cva_sensitivity_nettingset_{net}.csv':csv_report(('NettingSet','Time',
            'CvaHazardRateSensitivity','CvaSpreadSensitivity'),[])}


def render_mpor_native_xva(run, cubes, stored, assignments, portfolio, assembly, *,
                           params: Mapping[str,str], active_csa: Mapping[str,bool]):
    """Use named raw credit/funding curves and actual scoped CSA values.

    Native computes static named DVA and funding even when those flags are N.
    The selected inactive KVA/MVA configurations remain zero; unsupported
    active configurations are rejected rather than assigned false zero values.
    """
    if (params.get('allocationMethod')!='Marginal' or params.get('exposureProfiles')!='Y'
            or params.get('exposureProfilesByTrade')!='Y' or params.get('cva')!='Y'
            or params.get('exerciseNextBreak')!='N'
            or params.get('calculationType')!='Symmetric'
            or any(params.get(flag,'N')!='N' for flag in ('mva','kva','dynamicCredit','cvaSensi'))):
        raise UnsupportedInputError('source scoped MPOR report requires static Marginal Symmetric XVA')
    if set(active_csa)!=set(assignments.netting_sets):
        raise UnsupportedInputError('source CSA selection must match used netting sets')
    dates,identity=stored.dates,stored.identity
    quantile=float(params['quantile']); limit=float(params['marginalAllocationLimit'])
    trade_profiles=aggregate_exposures(stored,NettingAssignments(stored.trade_ids,stored.trade_ids),quantile=quantile)
    inactive_profiles=aggregate_exposures(stored,assignments,quantile=quantile)
    counterparty={}
    maturity={trade.trade_id:max(row.pay_date for row in portfolio.cashflows if row.trade_id==trade.trade_id)
              for trade in portfolio.trades}
    for trade in portfolio.trades:
        if counterparty.setdefault(trade.netting_set,trade.counterparty)!=trade.counterparty:
            raise UnsupportedInputError('netting set has mixed obligors')
        if trade.netting_set!=trade.counterparty:
            raise UnsupportedInputError('scoped MPOR source credit resolver requires matching netting and obligor IDs')
    own=params.get('dvaName','')
    names=tuple(sorted(set(counterparty.values()) | ({own} if own else set())))
    survival,recovery,refs,digest=build_selected_ccs_credit(assembly,names,dates)
    funding_views=resolve_funding_views(assembly,params=params,identity=identity,dates=dates)
    role=assembly.roles['pricing'].selector
    discount_ref=role.objects['DiscountingCurves'].values[stored.currency]
    discount=assembly.available_curves[discount_ref]
    factors=tuple(float(discount.discount(ql.Date.from_date(day))) for day in dates)
    values=np.asarray(stored.values,dtype=float)
    numeraires=run.generated.scenarios.numeraires[identity.measure_currency].T
    net_values={}; reports={}; xva_rows=[]
    for net in sorted(set(assignments.netting_sets)):
        idx=[i for i,key in enumerate(assignments.netting_sets) if key==net]
        default=values[idx].sum(axis=0); net_maturity=max(maturity[stored.trade_ids[i]] for i in idx)
        if active_csa[net]:
            result=build_ore_mpor_predecessor_xva(run,netting_set_id=net,cubes=cubes)
            profile=result.exposure.profiles
            signed=np.column_stack((default[:,0], np.asarray(result.exposure.stored_exposure).T))
            balance=np.column_stack((default[:,0], np.asarray(result.exposure.settled_collateral).T))
        else:
            profile=inactive_profiles[net];signed=default;balance=np.zeros_like(default)
            balance[:,0]=default[:,0]
        net_values[net]=signed
        cp_ref=refs[counterparty[net]]; own_ref=refs.get(own)
        cp_surv,own_surv=survival[cp_ref],survival[own_ref] if own_ref else (1.,)*len(dates)
        credit=CreditInputs(dates,cp_surv,own_surv,recovery[cp_ref],recovery[own_ref] if own_ref else 0.,
                            identity.day_counter,digest)
        plus,minus=marginal_exposures(values[idx],signed,balance,limit=limit)
        colva, side=_collateral_reports(run,net,dates,balance,numeraires,params,active_csa[net]);reports.update(side)
        def row_for(key,prof,marks,contract_maturity,trade_pos=None):
            is_net=trade_pos is None
            rows,basel=rows_from_deflated_profile(prof,discount_factors=factors,
                discount_reference=discount_ref,contract_maturity=contract_maturity,key=key,netting=is_net,
                expected_collateral=tuple(balance.mean(axis=0)) if is_net else None)
            pub=_published(prof)
            updated=[]
            for i,row in enumerate(rows):
                fields=dict(row.values,EPE=pub.epe[i],ENE=pub.ene[i])
                if not is_net:
                    fields.update(AllocatedEPE=float(plus[trade_pos,i]),AllocatedENE=float(minus[trade_pos,i]))
                updated.append(replace(row,values=fields))
            cr=compute_cva_dva(pub,credit)
            funding=funding_adjustments(views=funding_views,identity=identity,dates=dates,
                signed_marks=marks*numeraires,numeraires=numeraires,counterparty_survival=cp_surv,
                own_survival=own_surv)
            fields={field:None if not is_net and field in TRADE_ABSENT else 0. for field in XVA_FIELDS}
            fields.update(CVA=cr.cva,DVA=cr.dva,BaselEPE=basel[0],BaselEEPE=basel[1],**funding)
            if is_net:
                fields.update(colva,AllocatedCVA=cr.cva,AllocatedDVA=cr.dva)
            else:
                fields.update(AllocatedCVA=(1-credit.counterparty_recovery)*float(np.dot(plus[trade_pos,1:],-np.diff(cp_surv))),
                              AllocatedDVA=(1-credit.own_recovery)*float(np.dot(minus[trade_pos,1:],-np.diff(own_surv))))
            xva_rows.append(XvaRow(None if is_net else key,net,stored.currency,'Marginal',fields))
            renderer=render_netting_exposure if is_net else render_trade_exposure
            reports[f'exposure_{"nettingset" if is_net else "trade"}_{key}.csv']=renderer(dates[0],dates[-1],stored.currency,updated)
        row_for(net,profile,signed,net_maturity)
        for trade_pos,i in enumerate(idx):
            key=stored.trade_ids[i]
            row_for(key,trade_profiles[key],values[i],maturity[key],trade_pos)
    reports['xva.csv']=render_xva(stored.currency,xva_rows)
    return reports,net_values
