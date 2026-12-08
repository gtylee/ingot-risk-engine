"""Independent hand arithmetic for native accrued average and compound path rates."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
import QuantLib as ql

from ingot.scenario_pricing.lgm_fra import price_lgm_overnight_coupon


@pytest.mark.parametrize("averaged", [True, False])
def test_native_overnight_past_and_future_growth_distinguishes_mode(averaged):
    a,b,c = date(2026,12,7),date(2026,12,8),date(2026,12,9)
    # First observation already fixed at b; second is projected from the
    # conditional ratio. Distinct path rates and negative observations are
    # deliberate. Coupon accrual (Actual365) differs from index (Actual360).
    projection=object()
    class Market:
        paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=(b,c)),path_ids=(0,1))
        projection_curves={"IDX":SimpleNamespace(curve=projection)}
        conditional_projection_curves={}
        def conditional_bond(self,currency,today,at,*,curve):
            assert currency=="CCY" and today==b and curve is projection
            return np.array([1.,1.]) if at==b else np.array([.9998,1.0001])
        def cashflow_mark(self,currency,value,today,payment):
            assert payment==c
            return value
    fixings=SimpleNamespace(index=ql.FedFunds(),name="IDX",history={},
        backfill=lambda day: np.array([.03,-.005]))
    result=price_lgm_overnight_coupon(Market(),fixings,currency="CCY",value_dates=(a,b,c),
        fixing_dates=(a,b),accrual=2/365,signed_notional=-1e6,gearing=1.,spread=.001,
        payment_date=c,averaged=averaged)
    rates=np.array([.03,-.005])
    ratio=1/np.array([.9998,1.0001])
    growth=rates/360+np.log(ratio) if averaged else (1+rates/360)*ratio-1
    expected=-1e6*(2/365)*(growth*180+.001)
    assert result[0]==pytest.approx(expected,abs=1e-9)
    assert np.array_equal(result[1],np.zeros(2))
