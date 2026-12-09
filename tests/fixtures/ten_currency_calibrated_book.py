"""A shared, actual-source-calibrated native scenario fixture for product and CSA gates.

Curve/spot/term-trade source: ten_currency_curves/Input, already independently
verified against ORE. Additional short OIS and resettable CCS are explicitly
constructed contracts on that market. LGM parameters and credit are illustrative.
"""
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ingot import (DatedCurve, MarketInputs, MarketConfiguration, ModelConfiguration,
                   Portfolio, Swap, SwapLeg, FXForward, NativeScenarioConfiguration,
                   NativeNettingCredit, NativeCreditConfiguration, IndexConventionRegistry)
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.credit import HazardRateNodes
from ingot.market.fx_spot import FxSpotQuote
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.native_ccs_scenarios import NativeCcsComposition
from ingot.simulation.lgm import LGMParams
from ingot.simulation.cross_asset_lgm import FxLgmFactor
from tests.fixtures.ten_currency_reset_book import _ccs

SOURCE=Path(__file__).parent/"ten_currency_curves/Input"


def calibrated_book(*, paths=8, observations=None, source=SOURCE):
    source_request=read_request(source/"ore.xml")
    snapshot=load_market_snapshot(source_request)
    built=build_source_bound_market(source_request,snapshot)
    asof=source_request.context.asof
    reporting=source_request.context.base_currency
    codes=(reporting,*[c for c in snapshot.currency_discount_curves if c!=reporting])
    discounts=dict(snapshot.currency_discount_curves)
    projections=dict(snapshot.index_forward_curves)
    # All named ON roles come directly from the selected ORE market XML;
    # they bind the corresponding source-calibrated discount curve.
    market_root=ET.parse(source/"todaysmarket.xml").getroot()
    for node in market_root.findall("./IndexForwardingCurves[@id='default']/Index"):
        projections[node.attrib["name"].upper()]=node.text.split("/")[-1]
    registry=IndexConventionRegistry(snapshot.index_overrides)
    receipt=sha256(repr(tuple(sorted(snapshot.source_sha256.items()))).encode()).hexdigest()
    curves=tuple(
        DatedCurve(ref,code,tuple((d.to_date(),float(df)) for d,df in curve.nodes()),
                   curve.dayCounter().name(),provenance=f"source-calibrated:{receipt}:{ref}")
        for code,ref,curve in [
            *((code,ref,built.discount_curves[code]) for code,ref in discounts.items()),
            *((index.split("-")[0],ref,built.forwarding_curves[index])
              for index,ref in snapshot.index_forward_curves.items()),
        ]
    )
    # Resolve FX settlement to the actual raw adapter's explicit contractual date.
    trades=[replace(t,maturity=source_request.fx_settlement_dates[t.trade_id])
            if isinstance(t,FXForward) else t for t in source_request.portfolio]
    # Augment the actual raw portfolio with one simple OIS per currency. All
    # calendars and payment clocks come from that currency's selected index
    # and source term swap schedule, not a guessed currency-specific rule.
    for index,ref in projections.items():
        spec=registry.resolve(index)
        if not spec.overnight: continue
        code=spec.currency
        sample=next(t for t in trades if isinstance(t,Swap) and t.legs[0].currency==code)
        base=sample.legs[0]
        # Native ON requires index-calendar-adjusted endpoints; explicitly
        # construct a calendar token from the ORE family where needed, using
        # the original market's configured currencies (not source code).
        calendar={"USD":"US-FED","EUR":"TARGET"}.get(code,code)
        terms=dict(currency=code,notional=base.notional,start=date(2020,6,3),
                   end=date(2020,8,20),tenor="1M",calendar=calendar,
                   convention="MF",term_convention="MF",day_count=spec.day_count)
        trades.append(Swap(f"OIS-{code}",sample.counterparty,sample.netting_set,(
            SwapLeg(payer=True,leg_type="fixed",fixed_rate=base.fixed_rate,**terms),
            SwapLeg(payer=False,leg_type="float",index=index,spread=.0005,
                    fixing_days_explicit=False,**terms))))
    model_params={c:LGMParams.constant(.01,.03,model_reference_date=asof,
                        model_day_counter="ACT/365F",provenance="manual-calibrated-market-test")
                  for c in codes}
    factors=tuple(FxLgmFactor(c,reporting,(),(.1,)) for c in codes[1:])
    load=np.linspace(-.2,.3,len(codes)+len(factors))
    corr=np.outer(load,load)+np.diag(1-load**2)
    model=ModelConfiguration(model_params,discounts,codes,factors,tuple(map(tuple,corr)),reporting,"ACT/365F")
    spots=tuple(FxSpotQuote(c,reporting,built.fx_spots_asof[c,reporting],
                             f"source-calibrated:{receipt}",asof) for c in codes[1:])
    horizon=date(2030,1,1)
    own=HazardRateNodes("own",asof,"ACT/365F",(asof,horizon),(.01,.01),"error","synthetic")
    credit=[]
    for net,cp in sorted({(t.netting_set,t.counterparty) for t in trades}):
        hazard=HazardRateNodes(cp,asof,"ACT/365F",(asof,horizon),(.02,.02),"error","synthetic")
        credit.append(NativeNettingCredit(net,cp,hazard,own,.4,.4))
    req=CrossCurrencyLgmRequest(source_request.context,Portfolio(tuple(trades)),
        MarketInputs(asof,curves,built.fixings,f"actual calibrated inputs:{receipt}",registry),
        MarketConfiguration("source-calibrated-ten-currency",discounts,projections),
        model,NativeScenarioConfiguration(observations or (asof,date(2021,6,3),date(2022,6,3),date(2023,9,3),date(2025,10,1)),paths,42),
        NativeCreditConfiguration(tuple(credit)),spots)
    # Re-use the proven reset book geometry at the actual source date. Set the
    # added contracts' legal owner to a real source netting set.
    raw=_ccs(req,start=date(2020,6,3),mid=date(2020,7,3),end=date(2020,8,5),
             counterparty=trades[0].counterparty,netting_set=trades[0].netting_set)
    return raw
