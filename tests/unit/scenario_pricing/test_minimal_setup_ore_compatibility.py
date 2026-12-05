from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from ingot.market.minimal_setup_credit import build_minimal_setup_credit_funding_closure
from ingot.scenario_pricing.minimal_setup_ore_compatibility import (
    run_minimal_setup_ore_compatibility)


NATIVE=Path('/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input')
PINNED=Path('/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input')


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
