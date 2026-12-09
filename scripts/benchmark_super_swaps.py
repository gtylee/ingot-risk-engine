"""Exact net-only compression benchmark on independently generated native source.

Synthetic staggered dated-curve portfolio, not a live market or ORE XML
fixture. Each invocation is a fresh process; native comparison is deliberately
limited to a tractable book. Use --trades 100000 --paths 2048 for the scale gate.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, timedelta
from math import exp
import json
import resource
import sys
from time import perf_counter

import numpy as np

from ingot import (
    DatedCurve, FXForward, MarketConfiguration, MarketInputs, ModelConfiguration,
    NativeCreditConfiguration, NativeNettingCredit, NativeScenarioConfiguration,
    Portfolio, Swap, SwapLeg, ValuationContext, ValuationSettings,
    prepare_compressed_portfolio, CompressedAnalyticsRequest, run,
)
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.native_scenarios import compile_native_swap_cashflows
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from ingot.simulation.lgm import LGMParams

ASOF = date(2024, 2, 29)
HORIZON = date(2032, 2, 29)
CURRENCIES = (
    # code, named index, source calendar, discount rate, reporting spot
    ("EUR", "EUR-EURIBOR-3M", "TARGET", .032, 1.),
    ("USD", "USD-LIBOR-3M", "US", .046, .92),
    ("GBP", "GBP-LIBOR-3M", "UK", .041, 1.18),
    ("CHF", "CHF-LIBOR-3M", "CHF", .015, 1.06),
    ("JPY", "JPY-LIBOR-3M", "JP", .005, .0062),
)


def make_request(count, paths, *, diverse=False):
    """Curves, legal nets and differing schedules, with exactly 243 event dates."""
    if count < 20:
        raise ValueError("benchmark requires at least 20 trades to cover source currencies")
    curves, params, discounts, projections, spots, factors = [], {}, {}, {}, [], []
    templates, forwards = [], []
    for j, (currency, index, calendar, rate, spot) in enumerate(CURRENCIES):
        d, p = f"discount-{currency}", f"term-{index}"
        discounts[currency], projections[index] = d, p
        clock = "A365F" if j % 2 else "A360"
        for role, shift in [(d, 0.), (p, .004)]:
            knots = [(ASOF, 1.)]
            for month in range(6, 97, 6):
                day = date(2024 + (month + 1)//12, (month + 1)%12 + 1, 28)
                t = (day - ASOF).days / (365 if clock == "A365F" else 360)
                knots.append((day, exp(-(rate + shift + .0007*t) * t)))
            curves.append(DatedCurve(role, currency, tuple(knots), clock))
        params[currency] = LGMParams.constant(.008 + j*.002, .025 + j*.004,
            model_reference_date=ASOF, model_day_counter="ACT/365F" if j%2 else "ACT/360")
        for start in (date(2024,4,2), date(2024,7,2), date(2024,10,2), date(2025,1,2)):
            for years in (2, 3, 4, 5):
                end = date(start.year + years, start.month, start.day)
                nominal = 1e6 / spot
                templates.append(Swap(f"template-{len(templates)}","bank-0","net-0",(
                    SwapLeg(True,currency,nominal,"fixed",start,end,"6M",calendar,"MF","MF",clock,
                            fixed_rate=rate+.002),
                    SwapLeg(False,currency,nominal,"float",start,end,"3M",calendar,"MF","MF",clock,
                            index=index,spread=.001,fixing_days_explicit=False))))
        if j:
            spots.append(FxSpotQuote(currency,CURRENCIES[0][0],spot,"synthetic oriented source",ASOF))
            factors.append(FxLgmFactor(currency,CURRENCIES[0][0],(),(.09+j*.015,)))
            for year in (2024, 2025, 2026, 2027, 2028):
                for month in (4,7,10):
                    maturity = date(year,month,2)
                    forwards.append(FXForward(f"fx-{len(forwards)}","bank-0","net-0",maturity,
                        currency, 700000./spot, CURRENCIES[0][0], 700000.))

    # Include all source template events even on the smaller books, so
    # different scale runs use the same date grid and CRN path identity.
    settings = ValuationSettings()
    template_flows = compile_native_swap_cashflows(templates,settings)
    dates = {ASOF, date(2030,2,28), *(f.pay_date for f in template_flows),
             *(f.fixing_date for f in template_flows if f.fixing_date is not None),
             *(t.maturity for t in forwards)}
    if len(dates) > 243:
        raise ValueError(f"source event grid already contains {len(dates)} dates")
    remaining = 243 - len(dates)
    # Spread additional observation dates over the horizon without changing
    # contractual fixing/payment events.
    spread = [ASOF + timedelta(days=round(i * (max(dates)-ASOF).days/767))
              for i in range(1,767)]
    available = sorted(set(spread)-dates)
    for i in range(remaining):
        dates.add(available[round(i * (len(available)-1)/max(1,remaining-1))])
    assert len(dates)==243

    dim = len(CURRENCIES) + len(factors)
    correlation = np.eye(dim)*.82 + np.ones((dim,dim))*.18
    # Positive-semidefinite factor model; no dropped factor or model proxy.
    model = ModelConfiguration(params,discounts,tuple(c[0] for c in CURRENCIES),
        tuple(factors),tuple(map(tuple,correlation)),CURRENCIES[0][0],"ACT/ACT")
    own = HazardRateNodes("own-bank",ASOF,"ACT/365F",(ASOF,HORIZON),(.013,.014),"error","synthetic own")
    credits = []
    for j in range(5):
        cp = HazardRateNodes(f"bank-{j}",ASOF,"ACT/365F",(ASOF,HORIZON),
                             (.018+j*.002,.021+j*.002),"error","synthetic cp")
        credits.append(NativeNettingCredit(f"net-{j}",f"bank-{j}",cp,own,.4,.4))

    rng = np.random.default_rng(1597)
    trades = []
    swaps = fx = 0
    for i in range(count):
        n = int(rng.integers(0, 5))
        scale = float(rng.uniform(.15,3.0))
        direction = bool(rng.integers(0,2))
        common = dict(trade_id=f"source-{i:06}",counterparty=f"bank-{n}",netting_set=f"net-{n}")
        if i%5:
            # Cycling through independent dated templates prevents artificial
            # compression from relying on one identical start and maturity.
            template = templates[swaps % len(templates)]; swaps += 1
            fixed_shift = float(rng.normal(0.,.008))
            spread_shift = float(rng.uniform(-.0005,.001))
            legs = tuple(replace(leg,payer=leg.payer ^ direction,notional=leg.notional*scale,
                                 fixed_rate=leg.fixed_rate+fixed_shift if leg.leg_type=="fixed" else None,
                                 spread=leg.spread+spread_shift if leg.leg_type=="float" else 0.)
                         for leg in template.legs)
            trades.append(replace(template,**common,legs=legs))
        else:
            template = forwards[fx%len(forwards)]; fx += 1
            a,b = template.bought_amount*scale,template.sold_amount*scale*float(rng.uniform(.97,1.03))
            buy,sell = template.bought_currency,template.sold_currency
            if direction:
                a,b,buy,sell = b,a,sell,buy
            trades.append(replace(template,**common,bought_currency=buy,bought_amount=a,
                                  sold_currency=sell,sold_amount=b))

    if diverse:
        # Many separate legal netting sets and explicitly nonaligned
        # contractual dates. No assumption that all event grids fit 243 dates.
        n_nets = 20
        diverse_trades = []
        for i, trade in enumerate(trades):
            net = i % n_nets
            terms = dict(netting_set=f"net-{net}", counterparty=f"bank-{net}")
            if isinstance(trade, Swap):
                drift = i % 19
                legs = tuple(replace(leg,start=leg.start+timedelta(days=drift),
                    end=leg.end+timedelta(days=i%23)) for leg in trade.legs)
                diverse_trades.append(replace(trade, **terms, legs=legs))
            else:
                diverse_trades.append(replace(trade, **terms, maturity=trade.maturity+timedelta(days=i%17)))
        trades = diverse_trades
        credits = []
        for j in range(n_nets):
            cp = HazardRateNodes(f"bank-{j}",ASOF,"ACT/365F",(ASOF,HORIZON),
                                 (.018+j*.0003,.021+j*.0003),"error","synthetic cp")
            credits.append(NativeNettingCredit(f"net-{j}",f"bank-{j}",cp,own,.4,.4))

    return CrossCurrencyLgmRequest(ValuationContext(ASOF,CURRENCIES[0][0]), Portfolio(tuple(trades)),
        MarketInputs(ASOF,tuple(curves),{},"staggered synthetic dated curves"),
        MarketConfiguration("source",discounts,projections),model,
        NativeScenarioConfiguration(tuple(sorted(dates)),paths,1597),NativeCreditConfiguration(tuple(credits)),
        tuple(spots),settings)


def rss_gib():
    raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw/(1024**3 if sys.platform=="darwin" else 1024**2)


def compare(result, req):
    start=perf_counter()
    paths,exposure,xva=run_cross_currency_lgm(req)
    elapsed=perf_counter()-start
    assert paths.identity==result.paths.identity, "CRN path source differs"
    raw_error=deflated_error=profile_error=xva_error=0.
    for i, net in enumerate(result.portfolio.netting_sets):
        rows=[j for j,trade in enumerate(req.portfolio.trades) if trade.netting_set==net]
        for actual, expected, raw in (
            (result.raw_net_cube.values.array[i],exposure.raw_cube.marks.array[rows].sum(0),True),
            (result.deflated_net_cube.values.array[i],exposure.deflated_cube.values.array[rows].sum(0),False)):
            np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-11)
            err=float(np.max(np.abs(actual-expected)))
            if raw: raw_error=max(raw_error,err)
            else: deflated_error=max(deflated_error,err)
        for actual,expected in [(result.profiles[net],exposure.profiles[net]),
                               (result.deflated_profiles[net],exposure.deflated_profiles[net])]:
            for name in ("epe","ene","pfe"):
                if not hasattr(expected,name): continue
                a,b=np.asarray(getattr(actual,name)),np.asarray(getattr(expected,name))
                np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-11)
                profile_error=max(profile_error,float(np.max(np.abs(a-b))))
        for name in ("cva","dva"):
            a,b=getattr(result.xva.by_netting_set[net],name),getattr(xva.by_netting_set[net],name)
            np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-11)
            xva_error=max(xva_error,abs(a-b))
    return dict(native_seconds=elapsed,native_comparison_peak_rss_gib=rss_gib(),
                max_raw_error=raw_error,max_deflated_error=deflated_error,
                max_profile_error=profile_error,max_xva_error=xva_error)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades",type=int,default=100)
    parser.add_argument("--paths",type=int,default=2048)
    parser.add_argument("--backend",choices=("numpy","torch-cpu"),default="numpy")
    parser.add_argument("--compare",action="store_true",help="full independent native cube (max 160 trades)")
    parser.add_argument("--diverse",action="store_true",help="20 legal nets and nonaligned contractual events")
    args=parser.parse_args()
    if args.compare and args.trades>160:
        parser.error("full native-trade cube comparison deliberately limited to 160 trades")
    start=perf_counter()
    req=make_request(args.trades,args.paths,diverse=args.diverse)
    source=perf_counter()-start
    start=perf_counter()
    plan=prepare_compressed_portfolio(req.portfolio,context=req.context,
        market_configuration=req.market_configuration,fixings=req.market.fixings,settings=req.settings)
    compile_time=perf_counter()-start
    start=perf_counter()
    result=run(CompressedAnalyticsRequest(plan,req.market,req.model,req.scenario,req.credit,
        req.spots,backend=args.backend))
    evaluation=perf_counter()-start
    n,d=len(result.paths.path_ids),len(result.paths.grid.calendar_dates)
    assert n==args.paths and (d>=243 if args.diverse else d==243)
    report=dict(backend=args.backend,diverse=args.diverse,trades=args.trades,paths=n,dates=d,currencies=len(CURRENCIES),
        legal_nets=len(plan.netting_sets),schedule_geometries=plan.schedule_geometry_count,
        contribution_count=plan.audit.contribution_count,contract_buckets=len(plan.buckets),
        pricing_buckets=len(plan.pricing_buckets),pricing_compression_ratio=plan.pricing_compression_ratio,
        nonzero_pricing_buckets=sum(bool(b.constant or b.rate_slope) for b in plan.pricing_buckets),
        audit_bytes=plan.audit.retained_bytes,net_marks=len(plan.netting_sets)*n*d,
        hypothetical_full_trade_marks=args.trades*n*d,source_seconds=source,
        compile_seconds=compile_time,evaluate_seconds=evaluation,peak_rss_gib=rss_gib(),
        npv=result.npv,cva=result.xva.cva,dva=result.xva.dva)
    if args.compare:
        report.update(compare(result,req))
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
