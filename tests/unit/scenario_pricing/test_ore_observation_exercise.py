from datetime import date, timedelta

import numpy as np
import pytest
import QuantLib as ql

from ingot.scenario_pricing.ore_observation_exercise import (
    apply_observation_exercise, effective_exercise_rows, normal_option_continuation,
    rolled_normal_stddev, compile_observation_swap_flows,
)
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_ore_callable_swaption
from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms


def test_next_observation_maps_notice_without_replacing_contractual_dates():
    asof = date(2030, 1, 2)
    dates = tuple(asof + timedelta(days=i) for i in (0, 30, 60, 90))
    notices = tuple(asof + timedelta(days=i) for i in (20, 60, 100))
    assert effective_exercise_rows(dates, notices) == (1, 2, None)
    with pytest.raises(ValueError, match="one observation"):
        effective_exercise_rows(dates, (notices[0], notices[0] + timedelta(days=1)))


def test_multiple_effective_exercise_decisions_are_signed_and_pathwise():
    asof = date(2030, 1, 2)
    dates = tuple(asof + timedelta(days=i) for i in (0, 30, 60, 90))
    notices = tuple(asof + timedelta(days=i) for i in (20, 50))
    continuation = np.array([[4, 4, 4, 4], [2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0]])
    first = np.array([[0, 0, 0, 0], [3, 2, -1, 1], [-4, 999, 999, 999], [-1, 999, 999, 999]])
    second = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [9, 4, 0, -1], [15, -5, 0, -2]])
    long = apply_observation_exercise(dates=dates, notices=notices, continuation=continuation,
                                     residual_marks=(first, second), long=True)
    short = apply_observation_exercise(dates=dates, notices=notices, continuation=continuation,
                                      residual_marks=(first, second), long=False)
    assert long.exercise_event_by_path == (0, 1, -1, -1)
    assert short.exercise_event_by_path == long.exercise_event_by_path
    np.testing.assert_array_equal(long.marks,
        np.array([[4, 4, 4, 4], [3, 2, 2, 2], [-4, 4, 0, 0], [-1, -5, 0, 0]]))
    np.testing.assert_array_equal(short.marks, -long.marks)
    assert not long.marks.flags.writeable


def test_residual_retains_previous_coupon_without_rescaling_contract():
    fixture = Path(__file__).resolve().parents[3] / "tests/fixtures/ore_pinned_callable_swap_bermudan.xml"
    trade = ET.parse(fixture).getroot().find("./Trade")
    calendar = {"TARGET": ql.TARGET()}.__getitem__
    spec = resolve_ore_callable_swaption(trade, calendar_resolver=calendar,
        day_counter_resolver={"A360": ql.Actual360(), "ACT/ACT": ql.ActualActual(ql.ActualActual.ISDA)}.__getitem__,
        index_resolver={"EUR-EURIBOR-3M": ql.Euribor3M()}.__getitem__)
    terms = resolve_ore_exercise_terms(trade.find("./CallableSwapData/OptionData"),
        asof=date(2030, 1, 2), calendar_resolver=calendar)
    cutoff = terms.notice_dates[0]
    full = compile_observation_swap_flows(spec.underlying, "full", payer=True)
    option = compile_observation_swap_flows(spec.underlying, "option", payer=True, cutoff=cutoff)
    residual = compile_observation_swap_flows(spec.underlying, "residual", payer=True,
                                               cutoff=cutoff, retain_previous=True)
    for leg in (0, 1):
        all_rows = [flow for flow in full if flow.leg_no == leg]
        active = [flow for flow in option if flow.leg_no == leg]
        observed = [flow for flow in residual if flow.leg_no == leg]
        first_id = next(i for i, flow in enumerate(all_rows) if flow.accrual_start >= cutoff)
        assert [flow.cashflow_no for flow in active] == list(range(first_id, len(all_rows)))
        assert [flow.cashflow_no for flow in observed] == list(range(max(0, first_id-1), len(all_rows)))
        for row in observed:
            assert row.accrual == all_rows[row.cashflow_no].accrual
            assert row.notional == all_rows[row.cashflow_no].notional


def test_forward_variance_uses_elapsed_variance_and_source_floor():
    asof = date(2030, 1, 2)
    surface = ql.ConstantSwaptionVolatility(ql.Date(2, 1, 2030), ql.NullCalendar(),
        ql.Following, 0.01, ql.Actual365Fixed(), ql.Normal)
    expiry = asof + timedelta(days=730)
    valuation = asof + timedelta(days=365)
    std = rolled_normal_stddev(surface, valuation=valuation, expiry=expiry,
                               swap_length=5.0, decay_mode="ForwardVariance")
    assert std == pytest.approx(0.01)
    assert rolled_normal_stddev(surface, valuation=valuation, expiry=expiry,
                               swap_length=5.0, decay_mode="ConstantVariance") == pytest.approx(0.01)
    assert rolled_normal_stddev(surface, valuation=expiry, expiry=expiry,
                               swap_length=5.0, decay_mode="ForwardVariance") == 0
    zero = ql.ConstantSwaptionVolatility(ql.Date(2, 1, 2030), ql.NullCalendar(),
        ql.Following, 0.0, ql.Actual365Fixed(), ql.Normal)
    assert rolled_normal_stddev(zero, valuation=valuation, expiry=expiry,
                               swap_length=5.0, decay_mode="ForwardVariance") == pytest.approx(0.001)


def test_normal_continuation_is_bachelier_on_signed_swap_value():
    marks = np.array([[-50., 0., 50.], [-50., 0., 50.]])
    annuity = np.full(marks.shape, 1000.)
    computed = normal_option_continuation(marks, annuity, [.02, 0.0])
    expected = [ql.bachelierBlackFormula(ql.Option.Call, 0.0, value / 1000., .02, 1000.)
                for value in marks[0]]
    np.testing.assert_allclose(computed[0], expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(computed[1], [0., 0., 50.])
