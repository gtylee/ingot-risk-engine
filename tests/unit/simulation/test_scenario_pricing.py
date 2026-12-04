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
FIX2, END2 = date(2025,12,29), date(2026,7,1)
DATES2=(ASOF,FIX,START,FIX2,END,END2)

def view(r=.02, slope=0.):
    def yf(d): return (d-ASOF).days/365
    return ContinuousCurveView(ASOF,"ACT/365F","log-linear-discount",3.,"synthetic",yf,
                               lambda t:exp(-r*t-.5*slope*t*t))

def specs(payment_accrual=184/360):
    return (
        CashflowSpec("S",0,1,END,START,END,181/360,1_000_000,True,"EUR",fixed_rate=.02),
        CashflowSpec("S",1,1,END,START,END,payment_accrual,1_000_000,False,"EUR",index="EUR-EURIBOR-6M",fixing_date=FIX),
    )

def two_coupon_specs():
    return (
        CashflowSpec("S",0,0,END,START,END,184/360,1_000_000,True,"EUR",fixed_rate=.02),
        CashflowSpec("S",1,0,END,START,END,184/360,1_000_000,False,"EUR",index="EUR-EURIBOR-6M",spread=.001,fixing_date=FIX),
        CashflowSpec("S",0,1,END2,END,END2,181/360,1_000_000,True,"EUR",fixed_rate=.02),
        CashflowSpec("S",1,1,END2,END,END2,181/360,1_000_000,False,"EUR",index="EUR-EURIBOR-6M",spread=.002,fixing_date=FIX2),
    )

def run_on(dates, alpha=0., n=4, seed=4, curve=None):
    times=tuple((d-ASOF).days/365 for d in dates)
    grid=SimulationGrid(dates,times,"ACT/365F")
    model=LGMParams.constant(alpha,.03)
    params=MultiCcyLgmParams({"EUR":model},{},((1.,),))
    curve=curve or view()
    paths=simulate(params,{"EUR":curve},{},grid,SimulationConfig(n,seed,"EUR","EUR","LGM",run_id=f"run-{seed}"))
    return paths,model,curve

def run(alpha=0., n=4, seed=4):
    return run_on(DATES,alpha,n,seed)

def test_zero_vol_deterministic_value_fixing_and_payment_lifecycle():
    paths,model,curve=run()
    result=price_swap_paths(specs(),paths,{"EUR":curve},model)
    p_start=exp(-.02*(START-ASOF).days/365); p_end=exp(-.02*(END-ASOF).days/365)
    fwd=p_start/p_end-1
    expected=1_000_000*((fwd/(184/360))*(184/360)-(.02*(181/360)))*p_end
    assert result.values[0,0] == pytest.approx(expected,abs=1e-8)
    assert np.all(result.values[-1] == 0)
    assert result.paid_cashflows[-1,0] != 0
    assert result.identity == paths.identity
    with pytest.raises(ValueError,match="trade_id"):
        to_trade_mark_cube(result,"other-trade")

def test_accrual_mismatch_and_missing_historical_fixing_fail_closed():
    paths,model,curve=run()
    with pytest.raises(ValueError,match="accrual mismatch"):
        price_swap_paths(specs(payment_accrual=.5),paths,{"EUR":curve},model)
    from dataclasses import replace
    historical = tuple(replace(s, fixing_date=date(2024,12,30)) if s.index else s for s in specs())
    with pytest.raises(ValueError,match="missing historical fixing"):
        price_swap_paths(historical,paths,{"EUR":curve},model)

def test_seeded_cum_dividend_gain_martingale_and_exposure_bridge():
    paths,model,curve=run(alpha=.01,n=40_000,seed=91)
    result=price_swap_paths(specs(),paths,{"EUR":curve},model)
    numeraires=numeraire_paths_from_scenario(paths,"EUR")
    nvals=np.asarray(numeraires.values).T
    cum=result.values/nvals + np.cumsum(result.paid_cashflows/nvals,axis=0)
    for i in range(len(DATES)):
        se=float(cum[i].std(ddof=1)/np.sqrt(cum.shape[1]))
        assert abs(cum[i].mean()-result.values[0,0]) < 5*se+1e-8
    cube=to_trade_mark_cube(result,"S")
    discounted=deflate_marks(cube,numeraires)
    profiles=aggregate_exposures(discounted,NettingAssignments(("S",),("N",)))
    credit=CreditInputs(DATES,(1.,.99,.98,.97),(1.,.99,.98,.97),.4,.4,"ACT/365F")
    xva=compute_cva_dva(profiles["N"],credit)
    assert xva.cva >= 0 and xva.dva >= 0


def test_multiple_coupons_nonflat_curve_zero_vol_matches_independent_t0_price():
    curve=view(r=.017,slope=.006)
    paths,model,curve=run_on(DATES2,curve=curve)
    result=price_swap_paths(two_coupon_specs(),paths,{"EUR":curve},model)
    expected=0.0
    for start,end,fixed_accrual,float_accrual,spread in ((START,END,184/360,184/360,.001),
                                                           (END,END2,181/360,181/360,.002)):
        st,et=curve.time_from_date(start),curve.time_from_date(end)
        pstart,pend=curve.discount_time(st),curve.discount_time(et)
        expected += 1_000_000*((pstart/pend-1.0)+spread*float_accrual
                               -.02*fixed_accrual)*pend
    assert result.values[0,0] == pytest.approx(expected,abs=1e-8)
    assert result.paid_cashflows[DATES2.index(END),0] != 0
    assert result.paid_cashflows[-1,0] != 0
    assert np.all(result.values[-1] == 0)


def test_raw_fixings_spread_once_today_history_and_paid_flow_order():
    past_fix=date(2024,12,26); past_start=date(2024,12,30); past_end=date(2025,7,1)
    unpaid=CashflowSpec("S",1,4,past_end,past_start,past_end,183/360,1_000_000,False,"EUR",
                        index="EUR-EURIBOR-6M",spread=.003,fixing_date=past_fix)
    paid=CashflowSpec("S",1,99,date(2024,12,31),date(2024,6,30),date(2024,12,31),184/360,
                      1_000_000,False,"EUR",index="EUR-EURIBOR-6M",fixing_date=date(2024,6,26))
    today=CashflowSpec("S",1,5,END,START,END,184/360,1_000_000,False,"EUR",
                       index="EUR-EURIBOR-6M",spread=.002,fixing_date=ASOF)
    paths,model,curve=run_on(DATES)
    observed={("S",1,4):.0125,("S",1,5):.018}
    result=price_swap_paths((paid,unpaid,today),paths,{"EUR":curve},model,observed_fixings=observed)
    expected_unpaid=1_000_000*(183/360)*(.0125+.003)*curve.discount_date(past_end)
    expected_today=1_000_000*(184/360)*(.018+.002)*curve.discount_date(END)
    assert result.values[0,0] == pytest.approx(expected_unpaid+expected_today,abs=1e-8)
    with pytest.raises(ValueError,match="missing historical fixing"):
        price_swap_paths((paid,unpaid),paths,{"EUR":curve},model)


def test_parameter_curve_grid_and_path_arrays_are_bound_and_validated():
    from dataclasses import replace
    paths,model,curve=run()
    with pytest.raises(ValueError,match="model parameters differ"):
        price_swap_paths(specs(),paths,{"EUR":curve},LGMParams.constant(.01,.03))
    with pytest.raises(ValueError,match="curve provenance or values differ"):
        price_swap_paths(specs(),paths,{"EUR":view(r=.021)},model)
    changed_grid=SimulationGrid(DATES,(0.,(FIX-ASOF).days/365,(START-ASOF).days/365+.001,(END-ASOF).days/365),"ACT/365F")
    with pytest.raises(ValueError,match="grid differs"):
        replace(paths,grid=changed_grid)
    with pytest.raises(ValueError,match="finite"):
        replace(paths,rate_states={"EUR":np.zeros((2,2))})
    with pytest.raises(ValueError,match="finite"):
        bad_states=np.array(paths.rate_states["EUR"],copy=True)
        bad_states[1,0]=np.nan
        replace(paths,rate_states={"EUR":bad_states})
    with pytest.raises(ValueError):
        paths.rate_states["EUR"][0,0]=1.0


def test_fixing_shape_and_future_observed_history_are_rejected():
    paths,model,curve=run()
    key=("S",1,1)
    from dataclasses import replace
    today_specs=tuple(replace(row,fixing_date=ASOF) if row.index else row for row in specs())
    with pytest.raises(ValueError,match="one value per path"):
        price_swap_paths(today_specs,paths,{"EUR":curve},model,observed_fixings={key:np.array([.01,.02])})
    with pytest.raises(ValueError,match="future fixing cannot"):
        price_swap_paths(specs(),paths,{"EUR":curve},model,observed_fixings={key:.01})
    with pytest.raises(ValueError,match="finite"):
        price_swap_paths(today_specs,paths,{"EUR":curve},model,observed_fixings={("S",1,1):float("nan")})


def test_single_trade_index_and_payment_scope_fails_closed():
    from dataclasses import replace
    paths,model,curve=run()
    rows=specs()
    with pytest.raises(ValueError,match="exactly one trade"):
        price_swap_paths((replace(rows[0],trade_id="other"),rows[1]),paths,{"EUR":curve},model)
    with pytest.raises(ValueError,match="exactly EUR-EURIBOR-6M"):
        price_swap_paths((rows[0],replace(rows[1],index="USD-LIBOR-3M")),paths,{"EUR":curve},model)
    with pytest.raises(ValueError,match="delayed payment"):
        price_swap_paths((replace(rows[0],pay_date=date(2026,1,2)),rows[1]),paths,{"EUR":curve},model)


def test_multi_coupon_cum_dividend_gain_martingale_at_each_observation():
    paths,model,curve=run_on(DATES2,alpha=.01,n=40_000,seed=92)
    result=price_swap_paths(two_coupon_specs(),paths,{"EUR":curve},model)
    numeraires=np.asarray(numeraire_paths_from_scenario(paths,"EUR").values)
    gains=result.values.T/numeraires + np.cumsum(result.paid_cashflows.T/numeraires,axis=1)
    for observation in range(len(DATES2)):
        estimate=gains[:,observation]
        se=float(estimate.std(ddof=1)/np.sqrt(len(estimate)))
        assert abs(estimate.mean()-result.values[0,0]) < 5*se+1e-8
