
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.adapters.scenario_inputs.ore_sampled_curve import OreSampledCurve, pinned_sampled_tenors
from ingot.adapters.scenario_inputs.minimal_setup_sobol_observation import run_minimal_setup_sobol_observation
from ingot.simulation.lgm import LGM1F, LGMParams


NATIVE=NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_source_tenor_nodes_and_log_interpolation_are_distinct_from_direct_bond():
    actual=build_minimal_setup_actual_eur_basket(NATIVE,through_date=date(2080,12,31))
    model_configuration=resolve_minimal_setup_lgm_calibration(
        NATIVE,"EUR",actual.discount.source.day_counter)
    fit=fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    model=LGM1F(LGMParams(fit.alpha_times,fit.alpha_values,(),(fit.kappa,),
        model_reference_date=date(2016,2,5),model_day_counter='ACT/360'))
    tenors=pinned_sampled_tenors((NATIVE/'simulation.xml').read_bytes())
    day=date(2021,2,5)
    states=np.array([-.01,0.,.01])
    sampled=OreSampledCurve(day,actual.discount.source,model,states,tenors)
    qday=ql.Date(day.day,day.month,day.year)
    end=(qday+ql.Period('6M')).to_date()
    t=(day-date(2016,2,5)).days/360.
    maturity=t+(end-day).days/360.
    np.testing.assert_allclose(np.exp(sampled._logs[2]),
        model.conditional_bond(t,maturity,states,actual.discount.source),rtol=0,atol=1e-14)
    # ORE attaches the quote to the fixed asof+6M time, while the sampled
    # scenario quote itself was produced at observation+6M.
    assert np.max(abs(sampled.discount_date(end)-np.exp(sampled._logs[2])))>1e-6
    node2=(qday+ql.Period('1Y')).to_date()
    middle=day+(node2-day)//2
    assert np.isfinite(sampled.discount_date(middle)).all()
    with pytest.raises(ValueError,match='past date'):
        sampled.discount_date(day.replace(year=2020))


def test_sampled_observation_route_preserves_three_factor_prefix_and_t0():
    short=run_minimal_setup_sobol_observation(NATIVE,PYTHONORE,
        path_count=50,run_id='sampled-50',market_view='sampled_tenors')
    long=run_minimal_setup_sobol_observation(NATIVE,PYTHONORE,
        path_count=1000,run_id='sampled-1000',market_view='sampled_tenors')
    assert short.market_view==long.market_view=='sampled_tenors'
    np.testing.assert_array_equal(short.paths.rate_states['EUR'],long.paths.rate_states['EUR'][:,:50])
    np.testing.assert_array_equal(short.marks_eur,long.marks_eur[:,:50])
    assert short.marks_eur[0,0]==pytest.approx(short.ordinary_t0,abs=1e-8)
    assert short.backfilled_coupon_count==40
    assert short.xva.cva>0 and long.xva.dva>0
