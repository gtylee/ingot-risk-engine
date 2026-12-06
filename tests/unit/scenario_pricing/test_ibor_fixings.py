from datetime import date

import numpy as np
import pytest
import QuantLib as ql

from ingot.scenario_pricing.ibor_fixings import (
    IborCurveBinding,
    conditional_ibor_fixings,
    sampled_curve_ibor_fixing,
    _loglinear_flat_forward_discount,
)
from ingot.simulation.lgm import LGM1F, LGMParams


ASOF = date(2024, 1, 2)


class DatedCurve:
    def __init__(self, reference_date: date, rate: float):
        self.reference_date = reference_date
        self.day_counter = "ACT/360"
        self._day_counter = ql.Actual360()
        ql_asof = ql.Date(reference_date.day, reference_date.month, reference_date.year)
        self._curve = ql.FlatForward(ql_asof, rate, self._day_counter)

    def time_from_date(self, value: date) -> float:
        ql_date = ql.Date(value.day, value.month, value.year)
        return float(self._day_counter.yearFraction(
            ql.Date(self.reference_date.day, self.reference_date.month, self.reference_date.year),
            ql_date,
        ))

    def discount(self, time: float) -> float:
        return float(self._curve.discount(time))


def _model(alpha: float = 0.0) -> LGM1F:
    params = LGMParams.constant(
        alpha,
        0.03,
        model_reference_date=ASOF,
        model_day_counter="ACT/360",
        provenance="manual-index-fixing-test",
    )
    return LGM1F(params)


def test_resolved_non_eur_index_fixings_use_each_forwarding_curve():
    curve3m = DatedCurve(ASOF, 0.032)
    curve6m = DatedCurve(ASOF, 0.047)
    bindings = (
        IborCurveBinding("USD-LIBOR-3M", ql.USDLibor(ql.Period("3M")), curve3m),
        IborCurveBinding("USD-LIBOR-6M", ql.USDLibor(ql.Period("6M")), curve6m),
    )
    dates = (date(2024, 2, 5), date(2024, 3, 5))
    states = np.zeros((len(dates), 2))
    values = conditional_ibor_fixings(
        _model(), asof=ASOF, observation_dates=dates,
        state_paths=states, index_curves=bindings,
    )
    assert values["USD-LIBOR-3M"].shape == (2, 2)
    assert values["USD-LIBOR-6M"].shape == (2, 2)
    assert not np.allclose(values["USD-LIBOR-3M"], values["USD-LIBOR-6M"])
    for row, day in enumerate(dates):
        for binding in bindings:
            fixing_date = binding.index.fixingCalendar().adjust(
                ql.Date(day.day, day.month, day.year), ql.Following)
            value_date = binding.index.valueDate(fixing_date)
            maturity = binding.index.maturityDate(value_date)
            expected = binding.forwarding_curve._curve.forwardRate(
                value_date, maturity, binding.index.dayCounter(), ql.Simple,
            ).rate()
            assert values[binding.name][row] == pytest.approx(expected, abs=1e-14)
    assert not values["USD-LIBOR-3M"].flags.writeable


def test_conditional_fixings_change_with_the_explicit_factor_state():
    curve = DatedCurve(ASOF, 0.04)
    binding = IborCurveBinding("USD-LIBOR-3M", ql.USDLibor(ql.Period("3M")), curve)
    values = conditional_ibor_fixings(
        _model(0.02), asof=ASOF, observation_dates=(date(2024, 2, 5),),
        state_paths=np.array([[-0.01, 0.0, 0.01]]), index_curves=(binding,),
    )[binding.name][0]
    assert values[0] < values[1] < values[2]


def test_fixing_inputs_reject_bad_state_grid_and_curve_reference_date():
    binding = IborCurveBinding(
        "USD-LIBOR-3M", ql.USDLibor(ql.Period("3M")), DatedCurve(ASOF, 0.04))
    with pytest.raises(ValueError, match="finite \\[date,path\\]"):
        conditional_ibor_fixings(
            _model(), asof=ASOF, observation_dates=(date(2024, 2, 5),),
            state_paths=np.array([[np.nan]]), index_curves=(binding,),
        )
    wrong_curve = IborCurveBinding(
        "USD-LIBOR-3M", ql.USDLibor(ql.Period("3M")), DatedCurve(date(2024, 1, 3), 0.04))
    with pytest.raises(ValueError, match="reference date differs"):
        conditional_ibor_fixings(
            _model(), asof=ASOF, observation_dates=(date(2024, 2, 5),),
            state_paths=np.zeros((1, 1)), index_curves=(wrong_curve,),
        )


def test_sampled_curve_fixing_uses_fixed_tenor_axis_with_zero_model_volatility():
    curve = DatedCurve(ASOF, 0.047)
    index = ql.USDLibor(ql.Period("3M"))
    binding = IborCurveBinding("USD-LIBOR-3M", index, curve)
    day = date(2024, 2, 5)
    values = sampled_curve_ibor_fixing(
        _model(), binding, asof=ASOF, observation_date=day,
        state_paths=np.zeros(3),
        tenor_periods=(ql.Period("3M"), ql.Period("6M"), ql.Period("1Y")),
        curve_day_counter=ql.Actual360(),
    )
    qday = ql.Date(day.day, day.month, day.year)
    fixing_date = index.fixingCalendar().adjust(qday, ql.Following)
    value_date = index.valueDate(fixing_date)
    maturity_date = index.maturityDate(value_date)
    dc = ql.Actual360()
    qasof = ql.Date(ASOF.day, ASOF.month, ASOF.year)
    node_times = np.array([
        0.0,
        *(dc.yearFraction(qasof, qasof + period) for period in
          (ql.Period("3M"), ql.Period("6M"), ql.Period("1Y"))),
    ])
    node_log_discounts = -0.047 * np.array([
        0.0,
        *(dc.yearFraction(qday, qday + period) for period in
          (ql.Period("3M"), ql.Period("6M"), ql.Period("1Y"))),
    ])
    value_time = dc.yearFraction(qday, value_date)
    maturity_time = dc.yearFraction(qday, maturity_date)
    p_value = np.exp(np.interp(value_time, node_times, node_log_discounts))
    p_maturity = np.exp(np.interp(maturity_time, node_times, node_log_discounts))
    accrual = index.dayCounter().yearFraction(value_date, maturity_date)
    expected = (p_value / p_maturity - 1.0) / accrual
    assert values == pytest.approx([expected] * 3, rel=0.0, abs=1e-13)
    assert not values.flags.writeable


def test_sampled_curve_fixing_uses_explicit_loglinear_and_flat_forward_policy():
    times = np.array([0.0, 0.25, 0.5])
    log_discounts = -np.array([[0.0], [0.01], [0.02]])
    assert _loglinear_flat_forward_discount(times, log_discounts, 0.125) == pytest.approx(
        [np.exp(-0.005)], rel=0.0, abs=1e-15)
    assert _loglinear_flat_forward_discount(times, log_discounts, 0.75) == pytest.approx(
        [np.exp(-0.03)], rel=0.0, abs=1e-15)


def test_sampled_curve_fixing_rejects_model_clock_mismatch():
    curve = DatedCurve(ASOF, 0.047)
    binding = IborCurveBinding("USD-LIBOR-3M", ql.USDLibor(ql.Period("3M")), curve)
    params = LGMParams.constant(
        0.0, 0.03, model_reference_date=ASOF, model_day_counter="ACT/365F",
        provenance="manual-index-fixing-test",
    )
    with pytest.raises(ValueError, match="reference date or model clock differ"):
        sampled_curve_ibor_fixing(
            LGM1F(params), binding, asof=ASOF, observation_date=date(2024, 2, 5),
            state_paths=np.zeros(1), tenor_periods=(ql.Period("3M"), ql.Period("6M")),
            curve_day_counter=ql.Actual360(),
        )
