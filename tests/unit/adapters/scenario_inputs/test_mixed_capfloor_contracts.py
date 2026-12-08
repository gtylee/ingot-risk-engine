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


@pytest.mark.parametrize("setup,override,error", [
    ('<Parameter name="useAtParCouponsCurves">N</Parameter>', "", "useAtParCouponsCurves=N"),
    ('<Parameter name="useAtParCouponsTrades">N</Parameter>', "", "useAtParCouponsTrades=N"),
    ("", "<IborIndex><Id>GBP-LIBOR-6M</Id></IborIndex>", "explicit IborIndex overrides"),
    ("", "<OvernightIndex><Id>GBP-SONIA</Id></OvernightIndex>", "explicit OvernightIndex overrides"),
])
def test_mixed_capfloor_and_irs_guard_precedes_compilation_and_calibration(tmp_path, monkeypatch, setup, override, error):
    from hashlib import sha256
    from ingot.adapters.product_inputs.exposure_capfloor_terms import compile_mixed_capfloor_portfolio
    from ingot.adapters.scenario_inputs import exposure_linear_calibrated as linear
    ore = tmp_path / "ore.xml"
    conventions = tmp_path / "conventions.xml"
    ore.write_text(f"<ORE><Setup>{setup}</Setup></ORE>")
    conventions.write_text(f"<Conventions>{override}</Conventions>")
    assembly = SimpleNamespace(entrypoint=ore, source_files={"conventionsFile": conventions},
        source_sha256={"oreXml": sha256(ore.read_bytes()).hexdigest(),
                       "conventionsFile": sha256(conventions.read_bytes()).hexdigest()},
        product_types=("CapFloor", "Swap"), assert_sources_unchanged=lambda: None)
    monkeypatch.setattr(linear, "assemble_exposure_market", lambda *a, **k: assembly)
    monkeypatch.setattr(linear, "build_exposure_ccs_calibration_market",
                        lambda *a, **k: pytest.fail("unsupported source reached calibration"))
    with pytest.raises(UnsupportedInputError, match=error):
        compile_mixed_capfloor_portfolio(assembly)
    with pytest.raises(UnsupportedInputError, match=error):
        linear.build_exposure_linear_calibrated_run(ore)


def test_asof_fixing_policy_distinguishes_loaded_t0_and_scenario_backfill():
    import numpy as np
    from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings

    asof, update = date(2016, 2, 5), date(2016, 5, 6)
    prior = date(2016, 2, 4)
    name = "USD-LIBOR-3M"
    forecasts = {asof: np.array([.007, .007]), update: np.array([.02, .03])}
    market = SimpleNamespace(projection_curves={name:SimpleNamespace(currency="USD")},
        paths=SimpleNamespace(grid=SimpleNamespace(calendar_dates=(asof,update,date(2016,8,5))),path_ids=(0,1)),
        forward_rate=lambda name,today,*args:forecasts[today])
    index = ql.USDLibor(ql.Period("3M"))
    history = {prior: .012, asof: .04}
    native = LgmIndexFixings(market,name,index,history,asof_update_policy="scenario_backfill")
    frozen = LgmIndexFixings(market,name,index,history)
    period = (date(2016,2,9),date(2016,5,9),.25)
    np.testing.assert_array_equal(native.rate(asof,asof,*period), [.04,.04])
    np.testing.assert_array_equal(native.rate(update,asof,*period), [.02,.03])
    np.testing.assert_array_equal(native.rate(update,prior,*period), [.012,.012])
    np.testing.assert_array_equal(frozen.rate(update,asof,*period), [.04,.04])
    absent = LgmIndexFixings(market,name,index,{prior:.012},asof_update_policy="scenario_backfill")
    np.testing.assert_array_equal(absent.rate(asof,asof,*period), [.007,.007])
    np.testing.assert_array_equal(absent.rate(update,asof,*period), [.02,.03])
    with pytest.raises(ValueError, match="unsupported as-of fixing update policy"):
        LgmIndexFixings(market,name,index,history,asof_update_policy="invented")


@pytest.mark.parametrize("flag,include_today", [("Y",False),("N",True),("true",False),("false",True)])
def test_mixed_source_loader_filters_todays_fixings_according_to_config(tmp_path,flag,include_today):
    from ingot.adapters.product_inputs.exposure_capfloor_terms import load_mixed_exposure_fixings
    ore=tmp_path/"ore.xml"
    ore.write_text(f'<ORE><Setup><Parameter name="implyTodaysFixings">{flag}</Parameter></Setup></ORE>')
    fix=tmp_path/"fixings.txt"
    fix.write_text("2016-02-04 USD-LIBOR-3M .007\n2016-02-05 USD-LIBOR-3M .04\n2016-02-08 USD-LIBOR-3M .08\n")
    asof=date(2016,2,5)
    assembly=SimpleNamespace(asof=asof,entrypoint=ore,source_files={"fixingDataFile":fix},
                             assert_sources_unchanged=lambda:None)
    expected={("USD-LIBOR-3M",date(2016,2,4)):.007}
    if include_today:
        with pytest.raises(UnsupportedInputError,match="fixing-aware calibration"):
            load_mixed_exposure_fixings(assembly)
        # N remains valid without an observed as-of fixing.
        fix.write_text("2016-02-04 USD-LIBOR-3M .007\n")
    assert load_mixed_exposure_fixings(assembly)==expected
    ore.write_text('<ORE><Setup><Parameter name="fixingCutOffDate">2016-02-08</Parameter></Setup></ORE>')
    with pytest.raises(UnsupportedInputError,match="fixing cutoff"):
        load_mixed_exposure_fixings(assembly)


def test_source_collar_components_retain_shared_terms_and_distinct_strike_roles():
    from pathlib import Path
    from ingot.adapters.ore_trade_input import _parse_capfloor, _parse_capfloor_components

    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "fast_validation/pythonore_ported/capfloor_collar/Input/portfolio_capfloor.xml"
    leg = ET.parse(fixture).getroot().find("Trade")
    # Coincident numeric strikes still have distinct call/put identities.
    cap = leg.find("./CapFloorData/Caps/Cap")
    floor = ET.SubElement(leg.find("./CapFloorData/Floors"), "Floor")
    floor.text = cap.text
    args = (leg, "collar", "CP", "NS")
    components = _parse_capfloor_components(*args)
    assert [item.option_type for item in components] == ["cap", "floor"]
    assert all(item.trade_id == "collar" and item.position == -1
               and item.strike == float(cap.text) for item in components)
    assert len({(item.notional, item.index, item.start, item.end, item.fixing_days)
                for item in components}) == 1
    with pytest.raises(UnsupportedInputError, match="exactly one"):
        _parse_capfloor(*args)  # narrower standalone raw request remains fail-closed
    floor.set("startDate", "20160209")
    with pytest.raises(UnsupportedInputError, match="undated scalar"):
        _parse_capfloor_components(*args)
    floor.attrib.clear()
    ET.SubElement(leg.find("./CapFloorData/Floors"), "Floor").text = "0.01"
    with pytest.raises(UnsupportedInputError, match="at most one scalar"):
        _parse_capfloor_components(*args)
