from datetime import date

import numpy as np
import pytest
import QuantLib as ql

from ingot.scenario_pricing.ibor_fixings import (
    IborCurveBinding,
    conditional_ibor_fixings,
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
