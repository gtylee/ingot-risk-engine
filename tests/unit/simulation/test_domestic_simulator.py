from dataclasses import replace
from datetime import date, timedelta
from math import exp

import numpy as np
import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.domain import EvaluatedFXForward, FXForward
from ingot.scenario_pricing.domestic_fx import price_domestic_fx_forward
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT
from ingot.simulation.domestic_simulator import DOMESTIC_FACTOR_ORDER, simulate_domestic
from ingot.simulation.domestic_transition import DomesticGaussianSpec, domestic_transition
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.multicurrency import MultiCcyLgmParams
from ingot.simulation.random_streams import RandomStreamSpec


def setup(alpha_d=.012, alpha_f=.016, fx_vol=.12, paths=30000):
    asof = date(2026, 3, 11)
    dates = (asof, asof+timedelta(days=365), asof+timedelta(days=730))
    grid = SimulationGrid(dates, (0., 1., 2.))
    def curve(rate, currency):
        return ContinuousCurveView(asof, "ACT/365F", "FlatForward", 3.,
                                   currency, lambda d: (d-asof).days/365.,
                                   lambda t: exp(-rate*t))
    curves = {"EUR":curve(.025,"EUR"), "USD":curve(.017,"USD")}
    d = LGMParams.constant(alpha_d,.03,shift=.1,scaling=1.3)
    f = LGMParams.constant(alpha_f,.06,shift=-.1,scaling=.8)
    # MultiCcy order is EUR, USD, then USD/EUR.
    corr = ((1.,.25,-.2),(.25,1.,.35),(-.2,.35,1.))
    params = MultiCcyLgmParams({"EUR":d,"USD":f},{"USD/EUR":((),(fx_vol,))},corr)
    stream = RandomStreamSpec(91,2,DOMESTIC_FACTOR_ORDER,tuple(range(paths)))
    result = simulate_domestic(params,curves,1.09,grid,stream,"EUR","USD",run_id="fixed-domestic")
    return result, params, curves, stream


def test_seeded_moments_replay_and_martingales():
    paths, params, curves, stream = setup()
    repeat = simulate_domestic(params,curves,1.09,paths.grid,stream,"EUR","USD",run_id="fixed-domestic")
    assert np.array_equal(paths.log_fx_spot,repeat.log_fx_spot)
    assert paths.identity.measure == DOMESTIC_BANK_ACCOUNT
    spec = DomesticGaussianSpec(params.ir_params["EUR"],params.ir_params["USD"],
                                curves["EUR"],curves["USD"],(),(.12,),
                                ((1.,.25,-.2),(.25,1.,.35),(-.2,.35,1.)))
    expected = domestic_transition(spec,0.,1.,0.,0.)
    observations = np.stack((paths.rate_domestic[1],paths.rate_foreign[1],
                             paths.log_domestic_account[1],paths.log_foreign_account[1],
                             paths.log_fx_spot[1]-np.log(1.09)
                             -paths.log_domestic_account[1]+paths.log_foreign_account[1]
                             +.5*expected.covariance[4][4]),axis=0)
    assert np.all(np.abs(observations.mean(axis=1)-expected.mean) < 5*np.sqrt(np.diag(expected.covariance)/observations.shape[1])+1e-12)
    assert np.allclose(np.cov(observations),expected.covariance,rtol=.06,atol=2e-5)
    dmodel,fmodel=LGM1F(params.ir_params["EUR"]),LGM1F(params.ir_params["USD"])
    def gate(samples,target):
        assert abs(np.mean(samples)-target) < 5*np.std(samples,ddof=1)/np.sqrt(len(samples))+1e-10
    for row,t in ((1,1.),(2,2.)):
        bd=np.exp(-paths.log_domestic_account[row])
        gate(bd,curves["EUR"].discount(t))
        gate(bd*paths.fx_spot[row]/1.09,curves["USD"].discount(t))
        if row==1:
            gate(bd*dmodel.conditional_bond(t,2.,paths.rate_domestic[row],curves["EUR"]),curves["EUR"].discount(2.))
            gate(bd*paths.fx_spot[row]/1.09*fmodel.conditional_bond(t,2.,paths.rate_foreign[row],curves["USD"]),curves["USD"].discount(2.))


def test_zero_and_singular_limits_and_currency_orientation():
    paths,params,curves,stream=setup(0.,0.,0.,17)
    assert np.array_equal(paths.rate_domestic,np.zeros_like(paths.rate_domestic))
    assert np.array_equal(paths.rate_foreign,np.zeros_like(paths.rate_foreign))
    assert np.allclose(paths.fx_spot[-1],1.09*curves["USD"].discount(2.)/curves["EUR"].discount(2.))
    single,_,_,_=setup(0.,0.,.12,17)
    assert np.var(single.log_fx_spot[-1])>0
    with pytest.raises(ValueError,match="oriented"):
        simulate_domestic(params,curves,1.09,paths.grid,stream,"USD","EUR",run_id="wrong")


def test_antithetic_first_step_innovations_cancel():
    paths,params,curves,_=setup(paths=10)
    stream=RandomStreamSpec(23,2,DOMESTIC_FACTOR_ORDER,tuple(range(10)),antithetic=True)
    paired=simulate_domestic(params,curves,1.09,paths.grid,stream,"EUR","USD",run_id="anti")
    for values in (paired.rate_domestic,paired.rate_foreign,paired.log_domestic_account,
                   paired.log_foreign_account):
        centered=values[1]-values[1].mean()
        assert np.allclose(centered[:5],-centered[5:],atol=1e-14)
    spot_innovation=paired.log_fx_spot[1]-paired.log_fx_spot[1].mean()
    assert np.allclose(spot_innovation[:5],-spot_innovation[5:],atol=1e-14)


def test_curve_clock_label_must_match_even_when_date_mapping_matches():
    paths,params,curves,stream=setup(paths=11)
    asof=paths.grid.calendar_dates[0]
    wrong=ContinuousCurveView(asof,"ACT/360","FlatForward",3.,"USD",
                              lambda d:(d-asof).days/365.,lambda t:exp(-.017*t))
    with pytest.raises(ValueError,match="curve clock"):
        simulate_domestic(params,{"EUR":curves["EUR"],"USD":wrong},1.09,
                          paths.grid,stream,"EUR","USD",run_id="bad-clock")
    valid=simulate_domestic(params,curves,1.09,paths.grid,stream,
                            "EUR","USD",run_id="valid-clock")
    assert np.array_equal(valid.log_fx_spot,paths.log_fx_spot)


def test_stochastic_deliverable_forward_settlement_and_deflation():
    paths,params,curves,_=setup(paths=12000)
    settlement=paths.grid.calendar_dates[-1]
    trade=FXForward("fx1","cp","net",settlement,"USD",1e6,"EUR",1.1e6)
    evaluated=EvaluatedFXForward("fx1",curves["USD"].discount(2.),
                                 curves["EUR"].discount(2.),1.09,1.,"EUR","USD",1e6,settlement)
    invalid=replace(evaluated,notional_currency="EUR",notional=1.1e6)
    with pytest.raises(ValueError,match="metadata"):
        price_domestic_fx_forward(trade,invalid,paths,params.ir_params,curves)
    values=price_domestic_fx_forward(trade,evaluated,paths,params.ir_params,curves)
    target=1e6*1.09*curves["USD"].discount(2.)-1.1e6*curves["EUR"].discount(2.)
    assert np.allclose(values.marks[0],target,atol=1e-10)
    assert np.array_equal(values.marks[-1],np.zeros_like(values.marks[-1]))
    assert np.allclose(values.paid_cashflows[-1],1e6*paths.fx_spot[-1]-1.1e6)
    sample=values.deflated_cashflows[-1]
    assert abs(np.mean(sample)-target)<5*np.std(sample,ddof=1)/np.sqrt(len(sample))
    interim=values.deflated_marks[1]
    assert abs(interim.mean()-target)<5*interim.std(ddof=1)/np.sqrt(len(interim))
    bad=EvaluatedFXForward("fx1",curves["USD"].discount(2.),
                           curves["EUR"].discount(2.),1.10,1.,"EUR","EUR",1.1e6,settlement)
    with pytest.raises(ValueError,match="spot"):
        price_domestic_fx_forward(trade,bad,paths,params.ir_params,curves)
