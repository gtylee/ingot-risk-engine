
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.minimal_setup_native_coordinate import (
    run_minimal_setup_native_coordinate_eur)
from ingot.simulation.lgm import LGM1F, LGMParams


NATIVE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
PYTHONORE = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def _run(paths=256, seed=42, alpha=None):
    return run_minimal_setup_native_coordinate_eur(
        NATIVE, PYTHONORE, path_count=paths, seed=seed,
        run_id=f'ore-coordinate-{paths}-{seed}', alpha_override=alpha)


def test_source_clock_t0_bond_numeraire_and_maturity():
    result = _run()
    paths, curve = result.paths, result.actual.discount.source
    assert paths.grid.model_clock == 'ACT/360'
    assert len(result.observation_dates) == 81
    assert result.observation_dates[0] == date(2016, 8, 5)
    assert result.marks_eur[0,0] == pytest.approx(result.contract.npv, abs=1e-8)
    assert np.all(result.marks_eur[-1] == 0)
    assert np.all(paths.rate_states['EUR'][0] == 0)
    assert np.all(paths.numeraires['EUR'][0] == 1)
    params = LGMParams(result.fit.alpha_times,result.fit.alpha_values,(),(.03,),
        model_reference_date=result.contract.asof,model_day_counter='ACT/360')
    model = LGM1F(params)
    for i in (1,40,100):
        t = paths.grid.model_times[i]
        bond = model.conditional_bond(0,t,0,curve)
        assert bond == pytest.approx(curve.discount(t), abs=1e-13)
        discounted = (model.conditional_bond(t,paths.grid.model_times[-1],
                       paths.rate_states['EUR'][i],curve) / paths.numeraires['EUR'][i])
        mean = discounted.mean()
        se = discounted.std(ddof=1)/np.sqrt(len(discounted))
        assert abs(mean-curve.discount(paths.grid.model_times[-1])) <= 5*se+1e-12


def test_zero_volatility_and_seeded_source_credit():
    zero = _run(alpha=(0.,)*11)
    assert np.all(zero.marks_eur == zero.marks_eur[:,[0]])
    assert np.all(zero.paid_eur == zero.paid_eur[:,[0]])
    assert np.allclose(zero.deflated_gain(),zero.contract.npv,rtol=0,atol=2e-8)
    first, second = _run(),_run()
    assert np.array_equal(first.paths.rate_states['EUR'],second.paths.rate_states['EUR'])
    assert first.xva == second.xva
    assert first.xva.cva > 0 and first.xva.dva > 0
    assert 'endpoint default approximation' in first.credit_provenance


def test_seeded_cumdividend_gain_at_source_observations():
    result = _run(paths=4096)
    gain = result.deflated_gain()
    date_index = {day:i for i,day in enumerate(result.paths.grid.calendar_dates)}
    for day in result.observation_dates:
        sample = gain[date_index[day]]
        se = sample.std(ddof=1)/np.sqrt(len(sample))
        assert abs(sample.mean()-result.contract.npv) <= 5*se+1e-8
