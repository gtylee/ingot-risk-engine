
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.curve_views import curve_fingerprint
from ingot.adapters.product_inputs.minimal_setup_portfolio import value_original_minimal_setup_portfolio
from ingot.adapters.scenario_inputs.minimal_setup_sobol_observation import (
    _observation_marks, _source_stream, run_minimal_setup_sobol_observation)
from ingot.simulation.lgm import LGM1F, LGMParams
from ingot.simulation.paths import _grid_fingerprint


NATIVE=NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def _run(n):
    return run_minimal_setup_sobol_observation(NATIVE,PYTHONORE,
        path_count=n,run_id=f'original-observation-{n}')


def test_original_sobol_dimension_clock_prefix_and_model_binding():
    short,long=_run(50),_run(1000)
    assert len(short.paths.grid.calendar_dates)==82
    assert short.paths.grid.calendar_dates[1]==date(2016,8,5)
    assert short.paths.grid.model_clock=='ACT/360'
    assert short.paths.grid_fingerprint==_grid_fingerprint(short.paths.grid)
    assert short.paths.curve_fingerprints['EUR']==curve_fingerprint(
        _source_curve(),short.paths.grid.calendar_dates,
        short.paths.grid.model_times)
    assert short.stream_fingerprint != long.stream_fingerprint  # ordered path IDs bound
    np.testing.assert_array_equal(short.paths.rate_states['EUR'],
                                  long.paths.rate_states['EUR'][:,:50])
    np.testing.assert_array_equal(short.marks_eur,long.marks_eur[:,:50])
    assert short.backfilled_coupon_count==long.backfilled_coupon_count==40
    assert short.marks_eur[0,0]==pytest.approx(short.ordinary_t0,abs=1e-8)
    assert np.all(short.paths.numeraires['EUR'][0]==1)
    assert np.all(short.marks_eur[-1]==0)


def _source_curve():
    from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
    return build_minimal_setup_actual_eur_basket(NATIVE,through_date=date(2060,12,31)).discount.source


def test_ore_stream_increment_is_exact_first_factor_and_credit_is_seeded():
    result=_run(50)
    from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
    from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
    from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
    actual=build_minimal_setup_actual_eur_basket(NATIVE,through_date=date(2060,12,31))
    model_configuration=resolve_minimal_setup_lgm_calibration(
        NATIVE,"EUR",actual.discount.source.day_counter)
    fit=fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    params=LGMParams(fit.alpha_times,fit.alpha_values,(),(fit.kappa,),
        model_reference_date=date(2016,2,5),model_day_counter='ACT/360')
    model=LGM1F(params)
    stream=_source_stream(NATIVE,result.paths.grid.calendar_dates[1:],
        date(2016,2,5),50,result.source_simulation_sha256)
    draws=stream.draws()
    assert draws.shape==(81,3,50)
    for step in (0,1,40,80):
        times=result.paths.grid.model_times
        expected=np.sqrt(model.zeta(times[step+1])-model.zeta(times[step]))*draws[step,0]
        np.testing.assert_allclose(np.diff(result.paths.rate_states['EUR'],axis=0)[step],
                                   expected,rtol=0,atol=1e-16)
    assert result.xva.cva>0 and result.xva.dva>0
    assert _run(50).xva==result.xva
    contract=value_original_minimal_setup_portfolio(NATIVE,PYTHONORE)
    altered=replace(result.paths,curve_fingerprints={'EUR':'wrong-source'})
    with pytest.raises(ValueError,match='fingerprint'):
        _observation_marks(contract,actual,altered,model)
    with pytest.raises(ValueError,match='50-path or original 1000-path'):
        _source_stream(NATIVE,result.paths.grid.calendar_dates[1:],
            date(2016,2,5),51,result.source_simulation_sha256)
