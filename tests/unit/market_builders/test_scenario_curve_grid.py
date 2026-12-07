from datetime import date
from hashlib import sha256

import QuantLib as ql
import pytest

from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import (
    resolve_ore_exposure_sim_market_grid,
)
from ingot.errors import UnsupportedInputError


def _xml(tenors="3M,6M,1Y,2Y", interpolation="LogLinear", extrapolation="Y"):
    return (
        "<Simulation><Market><YieldCurves><Configuration>"
        f"<Tenors>{tenors}</Tenors><Interpolation>{interpolation}</Interpolation>"
        f"<Extrapolation>{extrapolation}</Extrapolation>"
        "</Configuration></YieldCurves></Market></Simulation>"
    ).encode()


def test_ore_simulation_curve_grid_samples_and_reconstructs_loglinear_discounts():
    source = _xml()
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    asof = ql.Date(5, 2, 2016)
    curve = ql.FlatForward(asof, 0.027, ql.Actual365Fixed(), ql.Continuous)
    curve.enableExtrapolation()
    sampled = grid.sample(curve, date(2016, 2, 5))
    assert grid.tenors == ("3M", "6M", "1Y", "2Y")
    assert sampled.allowsExtrapolation()
    tenors = tuple(ql.Period(token) for token in grid.tenors)
    node_dates = tuple(asof + tenor for tenor in tenors)
    for node in node_dates:
        assert sampled.discount(node) == pytest.approx(curve.discount(node), abs=1e-14)
    midpoint = asof + ql.Period(9, ql.Months)
    left, right = node_dates[1], node_dates[2]
    weight = (sampled.dayCounter().yearFraction(left, midpoint)
              / sampled.dayCounter().yearFraction(left, right))
    expected = sampled.discount(left) ** (1.0 - weight) * sampled.discount(right) ** weight
    assert sampled.discount(midpoint) == pytest.approx(expected, abs=1e-13)


def test_ore_simulation_curve_grid_rejects_changed_source_and_unsupported_recipe():
    source = _xml()
    digest = sha256(source).hexdigest()
    with pytest.raises(UnsupportedInputError, match="source changed"):
        resolve_ore_exposure_sim_market_grid(source, expected_sha256="0" * 64)
    unsupported = _xml(interpolation="LinearZero")
    with pytest.raises(UnsupportedInputError, match="unsupported ScenarioSimMarket curve grid"):
        resolve_ore_exposure_sim_market_grid(
            unsupported, expected_sha256=sha256(unsupported).hexdigest())


def test_ore_legacy_boolean_extrapolation_uses_pinned_flat_forward_default():
    source = _xml(extrapolation="N")
    grid = resolve_ore_exposure_sim_market_grid(
        source, expected_sha256=sha256(source).hexdigest())
    assert grid.extrapolation == "FlatFwd"
