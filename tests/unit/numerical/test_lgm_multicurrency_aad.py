"""Native multi-factor cross-currency CRN path and risk proof."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot import Portfolio, ModelConfiguration, MarketConfiguration, FXForward
from ingot.market.fx_spot import FxSpotQuote
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams
from ingot.aad_lgm_cross_currency import (
    CrossCurrencyLgmRequest, PreparedCrossCurrencyLgm, SparseLgmForwardCpu,
    evaluate_cross_currency_path_slice, differentiate_sparse_lgm_xva, run_cross_currency_lgm,
)
from ingot.numerical.backend import NumericalBackend
from tests.unit.numerical.test_lgm_xva_aad import request, ASOF
from tests.unit.numerical.test_lgm_cross_currency_aad import (
    _native_values, _compare_all, _signs, bumped_cross_request,
)


def multi_request(currencies=("USD","GBP","EUR"), *, paths=64, grid_dates=0):
    """Synthetic typed, independently native-valued local/foreign cross book.

    Each local swap resolves real named-index conventions and actual event
    calendars. Distinct curve clocks, FX quote units, economics, volatility
    and correlation preserve the full ordered state dependency.
    """
    from datetime import timedelta
    from ingot.domain.native_analytics import NativeCreditConfiguration
    dom=currencies[0]
    source=request("USD")
    base_swap=source.portfolio.trades[0]
    instruments={
        "USD":("US","USD-LIBOR-3M",1.0),
        "GBP":("UK","GBP-LIBOR-3M",1.28),
        "EUR":("TARGET","EUR-EURIBOR-3M",1.10),
        "CHF":("CHF","CHF-LIBOR-3M",1.13),
        "JPY":("JP","JPY-LIBOR-3M",.0068),
    }
    curves=[];discounts={};projections={};params={};trades=[];spots=[];factors=[]
    for i,code in enumerate(currencies):
        calendar,index,usd_spot=instruments[code]
        price=usd_spot/instruments[dom][2]
        notional=(1e6+2e5*i)/price
        # Foreign discounts deliberately alias projection for the last code
        # in the five-currency fixture, testing deduplicated physical leaves.
        discount=f"{code}-discount"
        projection=discount if len(currencies)==5 and i==4 else f"{code}-projection"
        dc="A360" if i%2==0 else "A365F"
        for c,ref in zip(source.market.curves,(discount,projection),strict=True):
            if c.curve_id=="projection" and ref==discount:
                continue
            curves.append(replace(c,currency=code,curve_id=ref,day_count=dc if c.curve_id=="discount" else "A365F",
                       knots=tuple((d,df if j==0 else df*(1-.002*i*j)) for j,(d,df) in enumerate(c.knots))))
        discounts[code]=discount;projections[index]=projection
        params[code]=LGMParams.constant(.009+.001*i,.02+.003*i,
            model_reference_date=ASOF,model_day_counter="ACT/360" if dc=="A360" else "ACT/365F")
        swap=replace(base_swap,trade_id=f"swap-{code}",netting_set="net" if i%2==0 else "other",
            legs=tuple(replace(leg,currency=code,notional=notional,payer=leg.payer if i%2==0 else not leg.payer,
                        start=date(2024,4,2+2*i),end=date(2026,4,2+2*i),
                        calendar=calendar,payment_calendar=calendar,index=index if leg.leg_type=="float" else None,
                        fixed_rate=.039+.001*i if leg.leg_type=="fixed" else None)
                        for leg in base_swap.legs))
        trades.append(swap)
        if i:
            spot=FxSpotQuote(code,dom,price,"explicit modeled source spot",ASOF)
            spots.append(spot)
            factors.append(FxLgmFactor(code,dom,(.8,),(.10+.013*i,.12+.016*i)))
            # Exactly known two legs, opposing orientation across factors.
            terms=(code,notional*.6,dom,notional*.6*price*(1-.003*i))
            if i%2==0:
                terms=(terms[2],terms[3],terms[0],terms[1])
            trades.append(FXForward(f"fx-{code}","cp",swap.netting_set,date(2025,5,2+i),*terms))
    # Native FXF marks each known foreign leg into reporting independently,
    # so a cross-foreign deliverable is supported without cross-spot inference.
    a,b=spots[0],spots[1]
    trades.append(FXForward("cross-foreign","cp","other",date(2025,10,7),
            a.base_currency,180000./a.rate,b.base_currency,181000./b.rate))
    dims=2*len(currencies)-1
    loadings=np.array([.18+.03*i if i%2==0 else -.23-.02*i for i in range(dims)])
    corr=np.outer(loadings,loadings)+np.diag(1-loadings**2)
    model=ModelConfiguration(params,discounts,currencies,tuple(factors),tuple(map(tuple,corr)),dom,"ACT/ACT")
    credit=NativeCreditConfiguration((source.credit.netting_sets[0],
        replace(source.credit.netting_sets[0],netting_set="other")))
    scenario=replace(source.scenario,path_count=paths)
    if grid_dates:
        # Select explicit observations only from dates not already required
        # by the native QL coupon/payment events. Exact target grid count,
        # without altering or dropping a contractual native event.
        from ingot.native_scenarios import compile_native_swap_cashflows
        from ingot.domain.trades import Swap
        flows=compile_native_swap_cashflows(tuple(t for t in trades if isinstance(t,Swap)),source.settings)
        mandatory=set(scenario.observation_dates)
        mandatory.update(f.pay_date for f in flows if f.pay_date>ASOF)
        mandatory.update(f.fixing_date for f in flows if f.pay_date>ASOF and
                         f.fixing_date is not None and f.fixing_date>ASOF)
        mandatory.update(t.maturity for t in trades if isinstance(t,FXForward))
        span=(scenario.observation_dates[-1]-ASOF).days
        available=tuple(ASOF+timedelta(days=i) for i in range(1,span)
                        if ASOF+timedelta(days=i) not in mandatory)
        n=grid_dates-len(mandatory)
        if not 0<=n<=len(available):
            raise ValueError("requested grid count is smaller than source events or calendar coverage")
        added={available[i*len(available)//n] for i in range(n)}
        scenario=replace(scenario,observation_dates=tuple(sorted(set(scenario.observation_dates)|added)))
    return CrossCurrencyLgmRequest(replace(source.context,base_currency=dom),Portfolio(tuple(trades)),
           replace(source.market,curves=tuple(curves)),
           MarketConfiguration("native-multicurrency",discounts,projections),model,scenario,credit,tuple(spots))


@pytest.mark.parametrize("currencies",[
    ("USD","GBP","EUR"),("USD","GBP","EUR","CHF","JPY"),("EUR","JPY","USD"),
])
def test_multicurrency_native_all_paths_and_all_spot_axes(currencies):
    ops=NumericalBackend.numpy()
    req=multi_request(currencies)
    plan=PreparedCrossCurrencyLgm(req,date_block_size=5)
    paths,ex,xva=run_cross_currency_lgm(req)
    assert plan.currencies==currencies and plan.scenario_identity==paths.identity
    assert plan.risk_axis.definitions[-len(req.spots):]==tuple(s.definition for s in req.spots)
    for ccy in currencies:
        np.testing.assert_array_equal(plan.rate_state(ccy),paths.rate_states[ccy])
    for factor in req.model.fx_factors:
        np.testing.assert_array_equal(np.exp(plan.fx_log_path(factor.pair)),paths.fx_spots[factor.pair])
    bound=SparseLgmForwardCpu(plan,backend=ops,path_batch_size=17,workspace_bytes=1024**2)
    _compare_all(plan,bound,paths,ex,xva)
    with pytest.raises(ValueError,match="explicitly modeled"):
        evaluate_cross_currency_path_slice(bound,pair=f"{currencies[1]}{currencies[2]}",
             date_start=0,path_start=0,path_stop=17)
    with pytest.raises(ValueError,match="orientation and order"):
        replace(req,spots=tuple(reversed(req.spots)))


@pytest.mark.parametrize("currencies",[
    ("USD","GBP","EUR"),("USD","GBP","EUR","CHF","JPY"),
])
def test_multicurrency_native_every_bump_and_aad(currencies):
    torch=pytest.importorskip("torch")
    req=multi_request(currencies)
    plan=PreparedCrossCurrencyLgm(req,date_block_size=5)
    ops=NumericalBackend.torch()
    bound=SparseLgmForwardCpu(plan,backend=ops)
    base_paths,base_ex,base_xva=run_cross_currency_lgm(req)
    base_sign=_signs(req,base_ex)
    narrow=differentiate_sparse_lgm_xva(plan,path_batch_size=17,graph_workspace_bytes=2*1024**2)
    wide=differentiate_sparse_lgm_xva(plan,path_batch_size=64)
    grads=np.array([g.values for g in (narrow.npv_gradient,narrow.cva_gradient,narrow.dva_gradient)])
    np.testing.assert_allclose(grads,np.array([g.values for g in
        (wide.npv_gradient,wide.cva_gradient,wide.dva_gradient)]),atol=1e-7,rtol=1e-10)
    assert all(k==s.definition.key for (k,_),s in zip(narrow.cva_spot_delta_per_unit,req.spots,strict=True))
    np.testing.assert_allclose((narrow.npv,narrow.cva,narrow.dva),_native_values(base_ex,base_xva),atol=1e-7)
    _compare_all(plan,bound,base_paths,base_ex,base_xva)
    # One spot's FX path must depend only on its own spot and model carries,
    # not another foreign FX factor's spot/discount. Direct graph checks.
    d0=5
    z=ops.array(plan.factor_values,requires_grad=True)
    for j,f in enumerate(req.model.fx_factors):
        diag=evaluate_cross_currency_path_slice(bound,pair=f.pair,factor_values=z,date_start=d0,path_start=3,path_stop=4)
        ds=torch.autograd.grad(diag.spot[0,0],z)[0].detach().numpy()
        expected=np.zeros(len(req.spots));expected[j]=float(diag.spot[0,0].detach())/req.spots[j].rate
        np.testing.assert_allclose(ds[-len(req.spots):],expected,atol=1e-12,rtol=1e-12)
    for i,key in enumerate(plan.risk_axis.keys):
        scale=1. if key.kind=="FX_SPOT" else 1e-4
        for h in (1e-6,1e-7,1e-8):
            shifted=[]
            for sign in (1,-1):
                changed=bumped_cross_request(req,plan,i,sign*h)
                p,ex,xva=run_cross_currency_lgm(changed)
                assert p.path_ids==plan.path_ids and p.grid.calendar_dates==plan.dates
                for ccy in currencies:
                    np.testing.assert_array_equal(p.rate_states[ccy],plan.rate_state(ccy))
                factors=np.array(plan.factor_values);factors[i]+=sign*h
                _compare_all(plan,bound,p,ex,xva,factors=ops.array(factors))
                if key.kind=="FX_SPOT":
                    for j,f in enumerate(req.model.fx_factors):
                        if key==req.spots[j].definition.key:
                            assert not np.array_equal(p.fx_spots[f.pair],base_paths.fx_spots[f.pair])
                        else:
                            np.testing.assert_array_equal(p.fx_spots[f.pair],base_paths.fx_spots[f.pair])
                elif key.qualifier.endswith("-projection"):
                    for f in req.model.fx_factors:
                        np.testing.assert_array_equal(p.fx_spots[f.pair],base_paths.fx_spots[f.pair])
                elif key.qualifier.endswith("-discount"):
                    for f in req.model.fx_factors:
                        affected=key.qualifier in (req.market_configuration.discount_curves[currencies[0]],
                                                  req.market_configuration.discount_curves[f.base_currency])
                        if affected:
                            assert not np.array_equal(p.fx_spots[f.pair],base_paths.fx_spots[f.pair])
                        else:
                            np.testing.assert_array_equal(p.fx_spots[f.pair],base_paths.fx_spots[f.pair])
                shifted.append((changed,ex,xva))
            up,down=shifted
            central=(_native_values(up[1],up[2])-_native_values(down[1],down[2]))/(2*h)
            if h==1e-6:
                np.testing.assert_allclose(central[0]*scale,grads[0,i]*scale,atol=1e-5,rtol=1e-6)
            if all(np.array_equal(a,b) for changed,ex,_ in shifted
                   for a,b in zip(_signs(changed,ex),base_sign,strict=True)):
                np.testing.assert_allclose(central[1:]*scale,grads[1:,i]*scale,atol=1e-5,rtol=1e-6)
                break
        else:
            pytest.fail(f"no sign-stable native local step for {key}")


def test_unambiguous_cross_foreign_only_keeps_direct_model_spots_and_rejects_missing_currency():
    from ingot.errors import UnsupportedAnalyticsError
    from ingot.domain.native_analytics import NativeCreditConfiguration
    req=multi_request()
    cross=next(t for t in req.portfolio.trades if t.trade_id=="cross-foreign")
    req=replace(req,portfolio=Portfolio((cross,)),
                credit=NativeCreditConfiguration((req.credit.netting_sets[1],)))
    plan=PreparedCrossCurrencyLgm(req,date_block_size=3)
    assert len(plan.zero_rates)==6 and len(plan.factor_values)==8
    ops=NumericalBackend.numpy()
    bound=SparseLgmForwardCpu(plan,backend=ops)
    _compare_all(plan,bound,*run_cross_currency_lgm(req))
    # Both modeled spots and local currency curves are retained; an
    # unrelated source currency cannot be supplied implicitly by a trade.
    with pytest.raises(UnsupportedAnalyticsError,match="modeled currencies"):
        replace(req,portfolio=Portfolio((replace(cross,bought_currency="AUD"),)))
    with pytest.raises(ValueError,match="orientation and order"):
        replace(req,spots=req.spots[:1])
