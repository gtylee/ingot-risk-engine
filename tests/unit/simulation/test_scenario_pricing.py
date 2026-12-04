from datetime import date
from math import exp

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.domain import CashflowSpec
from ingot.exposure import (CreditInputs, NettingAssignments, NumerairePaths,
                            aggregate_exposures, compute_cva_dva, deflate_marks)
from ingot.exposure import numeraire_paths_from_scenario
from ingot.scenario_pricing import price_swap_paths, to_trade_mark_cube
from ingot.simulation import LGMParams, MultiCcyLgmParams, SimulationConfig, SimulationGrid, simulate

ASOF, START, FIX, END = date(2025,1,1), date(2025,7,1), date(2025,6,27), date(2026,1,1)
DATES=(ASOF,FIX,START,END)

class Flat:
    def __init__(self,r): self.r=r
    def discount(self,t): return exp(-self.r*t)
    def instantaneous_forward(self,t): return self.r

def view(r=.02):
    def yf(d): return (d-ASOF).days/365
    return ContinuousCurveView(ASOF,"ACT/365F","log-linear-discount",2.,"synthetic",yf,lambda t:exp(-r*t))

def specs(payment_accrual=184/360):
    return (
        CashflowSpec("S",0,1,END,START,END,181/360,1_000_000,True,"EUR",fixed_rate=.02),
        CashflowSpec("S",1,1,END,START,END,payment_accrual,1_000_000,False,"EUR",index="EUR-EURIBOR-6M",fixing_date=FIX),
    )

def run(alpha=0., n=4, seed=4):
    grid=SimulationGrid(DATES,(0.,(FIX-ASOF).days/365,(START-ASOF).days/365,(END-ASOF).days/365),"ACT/365F")
    model=LGMParams.constant(alpha,.03)
    params=MultiCcyLgmParams({"EUR":model},{},((1.,),))
    paths=simulate(params,{"EUR":Flat(.02)},{},grid,SimulationConfig(n,seed,"EUR","EUR","LGM",run_id=f"run-{seed}"))
    return paths,model

def test_zero_vol_deterministic_value_fixing_and_payment_lifecycle():
    paths,model=run()
    result=price_swap_paths(specs(),paths,{"EUR":view()},model)
    p_start=exp(-.02*(START-ASOF).days/365); p_end=exp(-.02*(END-ASOF).days/365)
    fwd=p_start/p_end-1
    expected=1_000_000*((fwd/(184/360))*(184/360)-(.02*(181/360)))*p_end
    assert result.values[0,0] == pytest.approx(expected,abs=1e-8)
    assert np.all(result.values[-1] == 0)
    assert result.paid_cashflows[-1,0] != 0
    assert result.identity == paths.identity

def test_accrual_mismatch_and_missing_historical_fixing_fail_closed():
    paths,model=run()
    with pytest.raises(ValueError,match="accrual mismatch"):
        price_swap_paths(specs(payment_accrual=.5),paths,{"EUR":view()},model)
    from dataclasses import replace
    historical = tuple(replace(s, fixing_date=date(2024,12,30)) if s.index else s for s in specs())
    with pytest.raises(ValueError,match="missing historical fixing"):
        price_swap_paths(historical,paths,{"EUR":view()},model)

def test_seeded_cum_dividend_gain_martingale_and_exposure_bridge():
    paths,model=run(alpha=.01,n=40_000,seed=91)
    result=price_swap_paths(specs(),paths,{"EUR":view()},model)
    numeraires=numeraire_paths_from_scenario(paths,"EUR")
    nvals=np.asarray(numeraires.values).T
    cum=result.values/nvals + np.cumsum(result.paid_cashflows/nvals,axis=0)
    se=float(cum[-1].std(ddof=1)/np.sqrt(cum.shape[1]))
    assert abs(cum[-1].mean()-result.values[0,0]) < 5*se+1e-8
    cube=to_trade_mark_cube(result,"S")
    discounted=deflate_marks(cube,numeraires)
    profiles=aggregate_exposures(discounted,NettingAssignments(("S",),("N",)))
    credit=CreditInputs(DATES,(1.,.99,.98,.97),(1.,.99,.98,.97),.4,.4,"ACT/365F")
    xva=compute_cva_dva(profiles["N"],credit)
    assert xva.cva >= 0 and xva.dva >= 0
