from datetime import date, timedelta
from math import exp, log

import pytest

from ingot.curve_views import ContinuousCurveView
from ingot.lifecycle.types import (
    AsOfPaymentTreatment, CashflowId, FixingKey, FixingRequirement,
    LifecyclePlan, MissingFixingError, MissingTodayFixing, OffGridPolicy,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_market import (
    CloseoutMode, SimulationMarketGrid, open_path, update_path,
)


ASOF = date(2026, 1, 5)
DAY = timedelta(days=1)


def _curve(provenance="source-A"):
    return ContinuousCurveView(
        ASOF, "ACT/365F", "LogLinearDiscount", 10.0, provenance,
        lambda d: (d - ASOF).days / 365,
        lambda t: exp(-0.02 * t),
        ((0.0, 1.0), (10.0, exp(-0.2))),
    )


def _grid(curve=None):
    identity = ScenarioIdentity("run", "EUR", "EUR", "risk-neutral",
                                ASOF, "ACT/365F", ("A", "B"))
    return SimulationMarketGrid(identity, (ASOF, ASOF + DAY, ASOF + 2 * DAY),
                                (ASOF, ASOF + 2 * DAY, ASOF + 4 * DAY),
                                {"EUR": curve or _curve()})


def _plan():
    key = FixingKey("EUR-EURIBOR-6M", ASOF + DAY)
    return LifecyclePlan(
        ASOF, (), (), (), (), (FixingRequirement(key, CashflowId("swap", 1, 1)),),
        {}, {}, {}, MissingTodayFixing.REQUIRE, OffGridPolicy.REJECT,
        AsOfPaymentTreatment.PENDING, (ASOF, ASOF + DAY, ASOF + 2 * DAY),
    )


def test_source_grid_and_log_interpolation_use_exact_date_clock():
    grid = _grid()
    state = open_path(grid, "A")
    assert state.discount("EUR", ASOF) == 1.0
    assert state.discount("EUR", ASOF + DAY) == pytest.approx(exp(-.02 / 365))
    assert state.discount("EUR", ASOF + 4 * DAY) == pytest.approx(exp(-.08 / 365))
    with pytest.raises(ValueError, match="sampled pillar horizon"):
        state.discount("EUR", ASOF + 5 * DAY)
    with pytest.raises(ValueError, match="precedes evaluation"):
        state.discount("EUR", ASOF - DAY)


def test_path_updates_default_and_sticky_dates_and_resampling():
    grid = _grid()
    a = open_path(grid, "A")
    nodes = {"EUR": (1.0, .90, .80)}
    updated = update_path(a, ASOF + DAY, nodes)
    assert updated.evaluation_date == ASOF + DAY
    assert updated.discount("EUR", ASOF + 2 * DAY) == pytest.approx(.90 / exp(log(.90) / 2))
    sticky = update_path(a, ASOF + DAY, nodes,
                         evaluation_date=ASOF + 2 * DAY, mode=CloseoutMode.STICKY)
    assert sticky.observation_date == ASOF + DAY
    assert sticky.evaluation_date == ASOF + 2 * DAY
    assert sticky.discount("EUR", ASOF + 2 * DAY) == 1.0
    with pytest.raises(ValueError, match="default evaluation"):
        update_path(a, ASOF + DAY, nodes, evaluation_date=ASOF + 2 * DAY)
    with pytest.raises(ValueError, match="backward"):
        update_path(updated, ASOF, nodes)


def test_fixings_explicit_lock_and_aba_path_isolation():
    grid, plan = _grid(), _plan()
    key = plan.fixing_requirements[0].key
    a = open_path(grid, "A", plan)
    b = open_path(grid, "B", plan)
    with pytest.raises(MissingFixingError, match="missing explicit"):
        update_path(a, ASOF + DAY, grid.initial_nodes(), plan=plan)
    a1 = update_path(a, ASOF + DAY, grid.initial_nodes(), plan=plan,
                     observed_fixings={key: .031})
    b1 = update_path(b, ASOF + DAY, grid.initial_nodes(), plan=plan,
                     observed_fixings={key: .045})
    assert a1.fixings[key].value == .031
    assert b1.fixings[key].value == .045
    assert not a.fixings
    assert open_path(grid, "A", plan).fixings == a.fixings
    with pytest.raises(ValueError, match="overwritten"):
        update_path(a1, ASOF + DAY, grid.initial_nodes(), plan=plan,
                    observed_fixings={key: .09})
    with pytest.raises(ValueError, match="unscheduled"):
        update_path(a, ASOF + DAY, grid.initial_nodes(), plan=plan,
                    observed_fixings={FixingKey("OTHER", ASOF + DAY): .02})


def test_curve_identity_and_node_shape_fail_closed():
    grid = _grid()
    state = open_path(grid, "A")
    with pytest.raises(ValueError, match="identity changed"):
        type(state)(grid, "A", ASOF, ASOF, CloseoutMode.DEFAULT,
                    {"EUR": "source-B"}, grid.initial_nodes(), {})
    with pytest.raises(ValueError, match="pillar grid"):
        update_path(state, ASOF + DAY, {"EUR": (1.0, .9)})
    with pytest.raises(ValueError, match="declared horizon"):
        SimulationMarketGrid(grid.identity, grid.observation_dates,
                             (ASOF, ASOF + timedelta(days=4000)), {"EUR": _curve()})


def test_today_fixing_requires_explicit_observation_and_global_date_is_untouched():
    import QuantLib as ql

    grid = _grid()
    key = FixingKey("EUR-EURIBOR-6M", ASOF)
    plan = LifecyclePlan(
        ASOF, (), (), (), (), (FixingRequirement(key, CashflowId("swap", 1, 1)),),
        {}, {}, {}, MissingTodayFixing.REQUIRE, OffGridPolicy.REJECT,
        AsOfPaymentTreatment.PENDING, grid.observation_dates,
    )
    before = ql.Settings.instance().evaluationDate
    initial = open_path(grid, "A", plan)
    with pytest.raises(MissingFixingError, match="missing explicit"):
        update_path(initial, ASOF, grid.initial_nodes(), plan=plan)
    locked = update_path(initial, ASOF, grid.initial_nodes(), plan=plan,
                         observed_fixings={key: .03})
    assert locked.fixings[key].value == .03
    assert ql.Settings.instance().evaluationDate == before


def test_mutable_curve_callback_cannot_change_fresh_aba_path_or_source_identity():
    rate = {"value": .02}
    curve = ContinuousCurveView(
        ASOF, "ACT/365F", "LogLinearDiscount", 10.0, "same-label",
        lambda d: (d - ASOF).days / 365,
        lambda t: exp(-rate["value"] * t),
        ((0.0, 1.0),),
    )
    grid = _grid(curve)
    a = open_path(grid, "A")
    original = a.discount("EUR", ASOF + 4 * DAY)
    rate["value"] = .05
    b = open_path(grid, "B")
    again_a = open_path(grid, "A")
    assert b.discount("EUR", ASOF + 4 * DAY) == original
    assert again_a.discount("EUR", ASOF + 4 * DAY) == original
    new_grid = _grid(curve)
    assert new_grid.source_identities["EUR"] != grid.source_identities["EUR"]
    assert open_path(new_grid, "A").discount("EUR", ASOF + 4 * DAY) != original
    with pytest.raises(ValueError, match="identity changed"):
        type(a)(new_grid, "A", ASOF, ASOF, CloseoutMode.DEFAULT,
                a.curve_provenance, a.discount_nodes, {})
