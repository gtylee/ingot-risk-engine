from datetime import date, timedelta

import numpy as np
import pytest

from ingot.adapters.scenario_inputs.ore_mpor_depth import (
    MporCloseoutDepthSlice, MporDefaultCloseoutPair,
)
from ingot.adapters.scenario_inputs.ore_mpor_nolag import ore_sticky_nolag_closeout_exposure
from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments, NumerairePaths
from ingot.scenario_identity import ScenarioIdentity


def test_sticky_nolag_pair_deflates_closeout_depth_at_default_once():
    asof, first, second = date(2030, 1, 2), date(2030, 2, 1), date(2030, 3, 1)
    dates = (asof, first, second)
    identity = ScenarioIdentity("paired", "EUR", "EUR", "bank-account", asof,
                                "Actual/365 (Fixed)", (0, 1))
    default = DiscountedMarkCube(("T1",), dates, np.array([[[7., 8., 9.],
        [10., 11., 12.]]]), "EUR", identity.day_counter, identity.path_ids, identity)
    numeraires = NumerairePaths(dates, np.array([[1., 2., 4.], [1., 5., 10.]]),
                                identity.day_counter, identity.path_ids, identity)
    raw_closeout = MporCloseoutDepthSlice(("T1",), (first, second),
        (first + timedelta(days=14), second + timedelta(days=14)),
        np.array([[[20., 60.], [100., 200.]]]), "EUR", identity.day_counter,
        identity.path_ids, identity, 1)
    pair = MporDefaultCloseoutPair(default, raw_closeout, model_fingerprint="a"*64,
        source_sha256=(("csa", "b"*64), ("simulation", "c"*64)))

    result = pair.closeout_deflated_at_default(numeraires)

    assert result.source.default_dates == (first, second)
    np.testing.assert_array_equal(result.values, [[[10., 15.], [20., 20.]]])
    with pytest.raises(ValueError, match="numeraire"):
        pair.closeout_deflated_at_default(NumerairePaths(dates,
            np.ones((2, 3)), identity.day_counter, identity.path_ids,
            ScenarioIdentity("other", "EUR", "EUR", "bank-account", asof,
                             "Actual/365 (Fixed)", (0, 1))))


def test_pair_rejects_missing_or_misaligned_closeout_depth():
    asof, default, closeout = date(2030, 1, 2), date(2030, 2, 1), date(2030, 2, 15)
    identity = ScenarioIdentity("paired", "EUR", "EUR", "bank-account", asof,
                                "Actual/365 (Fixed)", (0,))
    cube = DiscountedMarkCube(("T1",), (asof, default), np.ones((1, 1, 2)),
        "EUR", identity.day_counter, identity.path_ids, identity)
    with pytest.raises(ValueError, match="axes"):
        MporCloseoutDepthSlice(("T1",), (default,), (closeout,), np.zeros((1, 1, 0)),
            "EUR", identity.day_counter, identity.path_ids, identity, 1)
    slice_ = MporCloseoutDepthSlice(("T1",), (default,), (closeout,), np.ones((1, 1, 1)),
        "EUR", identity.day_counter, identity.path_ids, identity, 1)
    with pytest.raises(ValueError, match="supported source controls"):
        MporDefaultCloseoutPair(cube, slice_, calculation_type="Symmetric",
            model_fingerprint="a"*64, source_sha256=(("simulation", "b"*64),))


def test_closeout_pair_requires_lifecycle_identity_for_exercise_trades():
    asof, default = date(2030,1,2), date(2030,2,1)
    identity=ScenarioIdentity("ex-state","EUR","EUR","bank-account",asof,
        "ACT/365F",(0,))
    with pytest.raises(ValueError,match="axes"):
        MporCloseoutDepthSlice(("Exercise-1",),(default,),
            (default+timedelta(days=14),),np.ones((1,1,1)),"EUR",
            identity.day_counter,identity.path_ids,identity,1,
            exercise_trade_ids=("Exercise-1",))
    frozen=MporCloseoutDepthSlice(("Exercise-1",),(default,),
        (default+timedelta(days=14),),np.ones((1,1,1)),"EUR",
        identity.day_counter,identity.path_ids,identity,1,
        exercise_trade_ids=("Exercise-1",),exercise_state_sha256="d"*64)
    assert frozen.exercise_state_sha256=="d"*64


def test_sticky_nolag_exposure_uses_default_cube_for_collateral_and_closeout_depth_for_xva():
    asof=date(2030,1,2); dates=(asof,asof+timedelta(days=2),asof+timedelta(days=4))
    identity=ScenarioIdentity("paired","USD","USD","bank-account",asof,"ACT/365F",(3,5))
    cube=DiscountedMarkCube(("T",),dates,np.array([[[100.,160.,200.],[100.,40.,-50.]]]),
        "USD",identity.day_counter,identity.path_ids,identity)
    pair=MporDefaultCloseoutPair(cube,MporCloseoutDepthSlice(("T",),dates[1:],
        (dates[1]+timedelta(days=14),dates[2]+timedelta(days=14)),
        np.array([[[400.,800.],[200.,-1000.]]]),"USD",identity.day_counter,
        identity.path_ids,identity,1),model_fingerprint="a"*64,
        source_sha256=(("csa","b"*64),("simulation","c"*64)))
    nums=NumerairePaths(dates,np.array([[1.,2.,4.],[1.,5.,10.]]),
        identity.day_counter,identity.path_ids,identity)
    terms=NettingSetTerms("CP","USD","USD-SOFR",0.,0.,0.,0.,0.,"FIXED",
        "1D","1D","2D",2,0.,0.,("USD",))
    ledger=PathwiseFixingLedger("USD-SOFR","USD","ACT/360","Yield/USD/SOFR",
        dates,dates,dates,tuple(day+timedelta(days=1) for day in dates),(1/360,)*3,
        ((0.,0.),)*3,identity.path_ids,identity,"test")

    result=ore_sticky_nolag_closeout_exposure(pair,NettingAssignments(("T",),("CP",)),
        terms,ledger,nums,maturity=dates[-1],quantile=.95)

    assert result.closeout_dates==pair.closeout_depth.closeout_dates
    assert result.settled_collateral==((160.,40.),(200.,-50.))
    assert result.closeout_exposure==((40.,0.),(0.,-50.))
    assert result.profiles.epe==pytest.approx((100.,20.,0.))
    assert result.profiles.ene==pytest.approx((0.,0.,25.))
