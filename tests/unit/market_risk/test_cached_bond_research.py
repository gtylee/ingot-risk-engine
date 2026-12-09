"""Independent actual lattice cache controls; no runtime pricing adapter."""
from dataclasses import replace

import numpy as np
import pytest

from ingot.products.callable_bond import HullWhiteCallableModel
from scripts._cached_bond_reference import (
    CachedCallable, CachedConvertible, callable_case, convertible_case, native_settings,
)
from scripts.benchmark_cached_bond_risk import benchmark_case


@pytest.mark.parametrize("mode",["relink_model","rebuild_model"])
def test_callable_cache_matches_public_around_near_par_call_and_returned_stress(mode):
    raw=callable_case()
    # Nearly deterministic model: a par call is close to the continuation
    # switch as forward discounting crosses the coupon-level yield. Check
    # both sides and return to the original market after an adverse jump;
    # exact switch location is not assumed on a finite lattice.
    case=replace(raw,model=HullWhiteCallableModel(.03,.0001,96))
    near=(case.contracts[0].bond.coupon_terms.fixed_rate-case.base_rates[0])/.005
    rows=np.asarray([[near-.02],[near],[near+.02],[7.],[-5.],[near],[0.],[near]])
    with native_settings(case.asof):
        reference=np.asarray([case.public_price(row) for row in rows])
        plan=CachedCallable(case,mode)
        actual=np.asarray([plan.price(row) for row in rows])
    np.testing.assert_allclose(actual,reference,rtol=1e-12,atol=2e-7)
    assert actual[1,0]==actual[5,0]==actual[7,0]
    assert actual[0,0]!=actual[2,0]


@pytest.mark.parametrize("mode",["relink_model","rebuild_model"])
def test_varied_callable_event_grids_and_nonflat_key_rate_source(mode):
    case=callable_case(True)
    assert len(case.contracts)==3 and len(case.axes)==4
    assert len({tuple(e.exercise_date for e in c.exercises) for c in case.contracts})==3
    mid=np.asarray([0.,.25,-.2,.1])
    rows=np.vstack((np.zeros(4),mid,np.asarray(case.stress),-mid,mid))
    with native_settings(case.asof):
        reference=np.asarray([case.public_price(row) for row in rows])
        plan=CachedCallable(case,mode)
        actual=np.asarray([plan.price(row) for row in rows])
    np.testing.assert_allclose(actual,reference,rtol=1e-12,atol=2e-7)
    np.testing.assert_array_equal(actual[1],actual[-1])


@pytest.mark.parametrize("complex_case",[False,True])
def test_convertible_quote_updates_near_redemption_conversion_parity(complex_case):
    case=convertible_case(complex_case)
    controls=[]
    for contract,market in zip(case.contracts,case.markets,strict=True):
        # Initial spot at redemption/conversion parity is not deterministic
        # terminal exercise; it is an economically informative near-money
        # source test for the actual European conversion lattice.
        parity=contract.bond.redemption_per100/(100*contract.conversion_ratio/contract.bond.face_amount)
        for spot in (parity-.01,parity,parity+.01):
            row=np.zeros(len(case.axes))
            row[1]=(spot/market.spot.value-1.)/.08
            controls.append(row)
    rows=np.vstack((controls,np.asarray(case.stress),np.zeros(len(case.axes)),controls))
    with native_settings(case.asof):
        reference=np.asarray([case.public_price(row) for row in rows])
        cached=CachedConvertible(case)
        actual=np.asarray([cached.price(row) for row in rows])
    np.testing.assert_allclose(actual,reference,rtol=1e-12,atol=2e-7)
    np.testing.assert_array_equal(actual[:len(controls)],actual[-len(controls):])


def test_research_partial_reports_statistical_and_funded_fallback_is_complete():
    result=benchmark_case(convertible_case(),(32,),None,True)["cases"][32]
    assert result["public_rebuild_rows"]==32 and result["public_max_trade_abs_difference"]<2e-7
    assert result["refinement"]["unique_exact_calls"]<32
    assert all(row["certification"]=="statistical_estimate_only"
               for row in result["refinement"]["tails"].values())
    full=result["funded_full_fallback"]
    assert full["exact_calls"]==32
    assert full["certification"]=="full_exact_weighted_reference"
    assert full["both_tails"]==result["exact_tails"]
