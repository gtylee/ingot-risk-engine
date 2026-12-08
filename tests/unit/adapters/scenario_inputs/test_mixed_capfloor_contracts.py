"""Pure mixed exposure source and coupon-clock contract tests."""
from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_capfloor_surface import resolve_exposure_optionlets
from ingot.capfloor.cubic_stripping import CubicOptionletGrid
from ingot.domain.cashflows import CashflowSpec
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_swap_paths import _coupon_period
from ingot.cashflows.ibor import ql_ibor_coupon_projection_period


def test_lgm_coupon_period_uses_index_lag_not_coupon_lag():
    index=ql.GBPLibor(ql.Period("6M"))
    assert index.fixingDays()==0
    flow=CashflowSpec("new-swap", 1, 1, date(2017,2,9), date(2016,8,9), date(2017,2,9),
        .5,1e6,True,"GBP",index="GBP-LIBOR-6M",fixing_date=date(2016,8,5))
    period=_coupon_period(index,flow,2)
    a,b,t=ql_ibor_coupon_projection_period(index,ql.Date.from_date(flow.fixing_date),
                                            ql.Date.from_date(flow.accrual_end),fixing_days=2,at_par=True)
    assert (period.value_date,period.maturity_date,period.accrual)==(a.to_date(),b.to_date(),t)
    assert period.maturity_date==date(2017,2,7)
    assert period.maturity_date!=flow.accrual_end


def test_cubic_grid_uses_selected_clock_for_dynamic_time_queries():
    asof=ql.Date(5,2,2016);dc=ql.Actual360()
    dates=(asof+180,asof+360,asof+720)
    grid=CubicOptionletGrid(asof,dc,dates,tuple(dc.yearFraction(asof,d) for d in dates),
                             (.01,.02),((.005,.006),(.006,.007),(.007,.008)),())
    assert grid.volatility_at_time(.75,.015)==grid.volatility(asof+270,.015)
    with pytest.raises(ValueError,match="invalid"):
        grid.volatility_at_time(float("nan"),.015)


@pytest.mark.parametrize("simulate,decay",[("true","ConstantVariance"),("false","ForwardVariance")])
def test_mixed_optionlet_source_rejects_unsupported_simulation_decay(tmp_path,simulate,decay):
    role=SimpleNamespace(selector=SimpleNamespace(objects={}))
    simulation=tmp_path/"simulation.xml"
    simulation.write_text(f"<Simulation><Market><CapFloorVolatilities><Simulate>{simulate}</Simulate>"
                          f"<ReactionToTimeDecay>{decay}</ReactionToTimeDecay></CapFloorVolatilities></Market></Simulation>")
    config=tmp_path/"curve.xml";config.write_text("<CurveConfiguration/>")
    ore=tmp_path/"source.xml";ore.write_text("<ORE><Setup/></ORE>")
    source=SimpleNamespace(assert_sources_unchanged=lambda:None,entrypoint=ore,
        roles={"pricing":role,"simulation":role},source_files={"simulationFile":simulation,"curveConfigFile":config})
    with pytest.raises((ValueError,UnsupportedInputError),match="[Ss]imulat|ConstantVariance"):
        resolve_exposure_optionlets(source,())
