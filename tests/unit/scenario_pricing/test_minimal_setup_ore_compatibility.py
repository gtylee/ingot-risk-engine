
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.adapters.model_inputs.minimal_setup_eur import build_minimal_setup_actual_eur_basket
from ingot.calibration.minimal_setup.ore_prorata import fit_minimal_eur_ore_convention
from ingot.adapters.model_inputs.minimal_setup import resolve_minimal_setup_lgm_calibration
from ingot.adapters.product_inputs.minimal_setup_portfolio import value_original_minimal_setup_portfolio
from ingot.adapters.scenario_inputs.minimal_setup_ore_compatibility import (
    run_minimal_setup_ore_compatibility)
from ingot.adapters.scenario_inputs.minimal_setup_sobol_observation import _observation_marks
from ingot.simulation.lgm import LGM1F, LGMParams


NATIVE=NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PINNED=PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def _run(count):
    return run_minimal_setup_ore_compatibility(NATIVE,PINNED,
        path_count=count,run_id=f'compat-{count}')


def test_ore_process_and_source_curve_clocks_are_distinct_and_bound():
    result=_run(50)
    paths=result.paths
    assert paths.grid.model_clock=='ACT/ACT-ISDA'
    assert paths.source_curve_clock=='ACT/360'
    assert paths.grid.calendar_dates[1]==date(2016,8,5)
    assert paths.grid.model_times[1]==pytest.approx(.4972677595628415,abs=1e-15)
    assert paths.source_curve_times[1]==pytest.approx(182/360,abs=1e-15)
    assert paths.identity.path_ids==tuple(range(50))
    assert len(paths.stream_fingerprint)==len(paths.curve_fingerprints['EUR'])==64
    assert paths.numeraires.shape==(82,50)
    assert np.all(paths.numeraires[0]==1)
    np.testing.assert_allclose(result.cube_marks_eur,
                               result.raw_marks_eur/paths.numeraires,rtol=0,atol=1e-10)
    assert result.cube_marks_eur[0,0]==pytest.approx(result.ordinary_t0,abs=1e-8)
    assert result.backfilled_coupon_count==40
    with pytest.raises(ValueError,match='split-clock'):
        replace(paths,source_curve_clock='ACT/365F')
    with pytest.raises(ValueError,match='split-clock'):
        replace(paths,source_curve_times=paths.grid.model_times)
    with pytest.raises(ValueError,match='split-clock'):
        replace(paths,source_curve_times=(float('nan'),)+paths.source_curve_times[1:])
    shifted=(0.,paths.grid.model_times[1]+1e-5,*paths.grid.model_times[2:])
    with pytest.raises(ValueError,match='split-clock'):
        replace(paths,grid=replace(paths.grid,model_times=shifted))


def test_repricing_rejects_bypassed_split_clock_metadata():
    result=_run(50)
    paths=result.paths
    actual=build_minimal_setup_actual_eur_basket(NATIVE,through_date=date(2080,12,31))
    model_configuration=resolve_minimal_setup_lgm_calibration(
        NATIVE,"EUR",actual.discount.source.day_counter)
    fit=fit_minimal_eur_ore_convention(actual,model_configuration,max_alpha=.2)
    model=LGM1F(LGMParams(fit.alpha_times,fit.alpha_values,(),(.03,),
        model_reference_date=date(2016,2,5),model_day_counter='ACT/360',
        provenance=f'minimal-ore-compat:{fit.source_simulation_sha256}:{fit.source_curve_digest}'))
    contract=value_original_minimal_setup_portfolio(NATIVE,PINNED)
    bad=SimpleNamespace(**{name:getattr(paths,name) for name in (
        'grid','identity','rate_states','model_fingerprints','curve_fingerprints',
        'source_curve_times')})
    bad.grid=replace(paths.grid,model_times=(0.,paths.grid.model_times[1]+1e-5,
                                                *paths.grid.model_times[2:]))
    with pytest.raises(ValueError,match='time maps'):
        _observation_marks(contract,actual,bad,model,market_view='sampled_tenors',
                           ore_process_compatibility=True)
    bad.grid=paths.grid
    bad.source_curve_times=(float('nan'),)+paths.source_curve_times[1:]
    with pytest.raises(ValueError,match='time maps'):
        _observation_marks(contract,actual,bad,model,market_view='sampled_tenors',
                           ore_process_compatibility=True)


def test_50_paths_are_prefix_of_original_1000_and_xva_endpoint_is_independent():
    short,long=_run(50),_run(1000)
    np.testing.assert_array_equal(short.paths.rate_states['EUR'],
                                  long.paths.rate_states['EUR'][:,:50])
    np.testing.assert_array_equal(short.cube_marks_eur,long.cube_marks_eur[:,:50])
    assert short.paths.stream_fingerprint!=long.paths.stream_fingerprint
    credit=build_minimal_setup_credit_funding_closure(PINNED)
    dates=short.exposures.dates
    qdates=[ql.Date(d.day,d.month,d.year) for d in dates]
    cp=[float(credit.cpty_a.survivalProbability(d,True)) for d in qdates]
    own=[float(credit.bank.survivalProbability(d,True)) for d in qdates]
    cva=sum((1-credit.cpty_recovery)*short.exposures.epe[i]*(cp[i-1]-cp[i])
            for i in range(1,len(dates)))
    dva=sum((1-credit.bank_recovery)*short.exposures.ene[i]*(own[i-1]-own[i])
            for i in range(1,len(dates)))
    assert short.xva.cva==pytest.approx(cva,abs=1e-10)
    assert short.xva.dva==pytest.approx(dva,abs=1e-10)
    assert short.exposures.epe[0]==pytest.approx(short.ordinary_t0,abs=1e-8)
