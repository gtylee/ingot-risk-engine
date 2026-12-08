from datetime import date

import numpy as np
import pytest

from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, ExposureProfiles, NettingAssignments,
    NumerairePaths, TradeMarkCube, aggregate_exposures, compute_cva_dva,
    aggregate_raw_exposures, deflate_marks, numeraire_paths_from_date_path,
    numeraire_paths_from_scenario,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.curve_views import ContinuousCurveView

D = (date(2025, 1, 1), date(2026, 1, 1))
CLOCK = "annual-grid"
PATHS = ("p0", "p1")
IDENTITY = ScenarioIdentity("test-run", "USD", "USD", "LGM", D[0], CLOCK, PATHS)


def mark_cube(ids, marks):
    return TradeMarkCube(ids, D, marks, "USD", CLOCK, PATHS, IDENTITY)


def nums(values):
    return NumerairePaths(D, values, CLOCK, PATHS, IDENTITY)


def credit(cpty=(1, .8), own=(1, .5), rc=.4, ro=.25):
    return CreditInputs(D, cpty, own, rc, ro, CLOCK, "synthetic-survival-curves")


def test_net_before_positive_negative_expectation_and_pfe():
    raw = mark_cube(("a", "b"), (((10, 10), (-10, -10)), ((-10, -10), (10, 10))))
    profile = aggregate_exposures(deflate_marks(raw, nums(((1, 1), (1, 1))),),
                                  NettingAssignments(("a", "b"), ("n", "n")))["n"]
    assert profile.epe == (0, 0)
    assert profile.ene == (0, 0)
    assert profile.pfe == (0, 0)


def test_exposure_sign_reversal_swaps_epe_and_ene():
    raw = mark_cube(("a",), (((2, -4), (6, -2)),))
    profile = aggregate_exposures(deflate_marks(raw, nums(((1, 1), (1, 1)))),
                                  NettingAssignments(("a",), ("n",)))["n"]
    assert profile.epe == (4, 0)
    assert profile.ene == (0, 3)


def test_raw_exposure_aggregation_keeps_currency_marks_undeflated():
    raw = mark_cube(("a",), (((2, -4), (6, -2)),))
    profile = aggregate_raw_exposures(
        raw, NettingAssignments(("a",), ("n",)))['n']
    assert isinstance(profile, ExposureProfiles)
    assert profile.epe == (4, 0)
    assert profile.ene == (0, 3)
    assert profile.pfe == (6, 0)
    with pytest.raises(TypeError, match="TradeMarkCube"):
        aggregate_raw_exposures(
            deflate_marks(raw, nums(((1, 2), (1, 2)))),
            NettingAssignments(("a",), ("n",)),
        )


def test_numeraire_division_once_and_pfe_quantile_convention():
    raw = mark_cube(("a",), (((2, 8), (6, 4)),))
    discounted = deflate_marks(raw, nums(((1, 2), (1, 2))))
    profile = aggregate_exposures(discounted, NettingAssignments(("a",), ("n",)), quantile=.5)["n"]
    np.testing.assert_array_equal(discounted.values, (((2, 4), (6, 2)),))
    assert profile.epe == (4, 3)
    assert profile.pfe == (6, 4)


def test_deflated_profile_xva_does_not_discount_twice():
    # At t1: raw EPE=100, N=1.25 => deflated EPE=80; LGD=.6, default=.1.
    raw = mark_cube(("a",), (((0, 100), (0, 100)),))
    n = nums(((1, 1.25), (1, 1.25)))
    prof = aggregate_exposures(deflate_marks(raw, n), NettingAssignments(("a",), ("n",)))["n"]
    assert prof.epe == (0, 80)
    result = compute_cva_dva(prof, credit(cpty=(1, .9), own=(1, .9), rc=.4, ro=.4))
    assert result.cva == pytest.approx(4.8)


def test_cva_dva_endpoint_exact_values_and_recovery_one():
    profiles = DeflatedExposureProfiles(D, (0, 10), (0, 4), (0, 0), "USD", CLOCK, PATHS, IDENTITY)
    result = compute_cva_dva(profiles, credit())
    assert result.cva == pytest.approx(1.2)
    assert result.dva == pytest.approx(1.5)
    full_recovery = credit(rc=1, ro=1)
    assert compute_cva_dva(profiles, full_recovery) == type(result)(0, 0)


def test_raw_profile_rejected_and_zero_hazard_or_exposure_is_zero():
    raw = ExposureProfiles(D, (0, 10), (0, 4), (0, 0), "USD", CLOCK, PATHS, IDENTITY)
    with pytest.raises(TypeError, match="deflated"):
        compute_cva_dva(raw, credit())
    profile = DeflatedExposureProfiles(D, (0, 10), (0, 4), (0, 0), "USD", CLOCK, PATHS, IDENTITY)
    result = compute_cva_dva(profile, credit(cpty=(1, 1), own=(1, 1)))
    assert (result.cva, result.dva) == (0, 0)
    zero = DeflatedExposureProfiles(D, (0, 0), (0, 0), (0, 0), "USD", CLOCK, PATHS, IDENTITY)
    result = compute_cva_dva(zero, credit())
    assert (result.cva, result.dva) == (0, 0)


def test_simulator_date_path_layout_adapter_and_normalization():
    adapted = numeraire_paths_from_date_path(D, ((1, 1), (1.2, 1.25)), clock_id=CLOCK, identity=IDENTITY)
    np.testing.assert_array_equal(adapted.values, ((1, 1.2), (1, 1.25)))
    with pytest.raises(ValueError, match="normalized"):
        nums(((1.1, 1), (1, 1)))


def test_actual_scenario_paths_adapt_and_measure_currency_is_checked():
    from ingot.simulation import LGMParams, MultiCcyLgmParams, SimulationConfig, SimulationGrid, simulate
    class Flat:
        reference_date = D[0]
        day_counter = CLOCK
        interpolation = "flat-rate"
        horizon = 2.0
        provenance = "unit-test-zero-curve"
        extrapolation_policy = "flat-forward"
        def discount(self, t): return 1.0
        def instantaneous_forward(self, t): return 0.0
    grid = SimulationGrid(D, (0.0, 1.0), CLOCK)
    params = MultiCcyLgmParams({"USD": LGMParams.constant(.1, .01)}, {}, ((1.,),))
    paths = simulate(params, {"USD": Flat()}, {}, grid, SimulationConfig(2, 7, "USD", "USD", "LGM"))
    adapted = numeraire_paths_from_scenario(paths, "USD")
    np.testing.assert_array_equal(adapted.values, paths.numeraires["USD"].T)
    assert adapted.identity == paths.identity
    with pytest.raises(ValueError, match="measure currency"):
        numeraire_paths_from_scenario(paths, "EUR")


def test_continuous_curve_view_checks_dates_time_horizon_and_positive_df():
    view = ContinuousCurveView(D[0], "ACT/365F", "log-linear-discount", 2.0, "test",
                               lambda d: (d-D[0]).days/365.0, lambda t: __import__('math').exp(-.02*t))
    assert view.discount_date(D[0]) == pytest.approx(1.0)
    assert view.discount_time(1.0) == pytest.approx(__import__('math').exp(-.02))
    assert view.instantaneous_forward_time(.5) == pytest.approx(.02, abs=1e-8)
    assert view.discount(0.0) == pytest.approx(1.0)
    assert view.instantaneous_forward(0.0) == pytest.approx(.02, abs=1e-8)
    assert view.instantaneous_forward_time(1e-10) == pytest.approx(.02, abs=1e-8)
    assert view.instantaneous_forward(view.horizon) == pytest.approx(.02, abs=1e-8)
    with pytest.raises(ValueError, match="horizon"):
        view.discount_time(3.0)


def test_scenario_clock_aliases_are_canonical_and_credit_requires_provenance():
    from ingot.scenario_identity import canonical_day_counter
    assert canonical_day_counter("Actual/360") == canonical_day_counter("ACT/360") == "ACT/360"
    assert canonical_day_counter("Actual/365 (Fixed)") == canonical_day_counter("ACT/365F") == "ACT/365F"
    identity = ScenarioIdentity("clock-test", "USD", "USD", "LGM", D[0],
                                "Actual/365 (Fixed)", PATHS)
    assert identity.day_counter == "ACT/365F"
    profile = DeflatedExposureProfiles(D, (0, 1), (0, 0), (0, 0), "USD",
                                       "ACT/365F", PATHS, identity)
    matching_credit = CreditInputs(D, (1, .9), (1, .9), .4, .4,
                                   "Actual/365 (Fixed)", "independent-credit-source")
    assert compute_cva_dva(profile, matching_credit).cva >= 0
    with pytest.raises(ValueError, match="provenance"):
        CreditInputs(D, (1, .9), (1, .9), .4, .4, "ACT/365F", "")


@pytest.mark.parametrize("build", [
    lambda: mark_cube(("a",), (((1,), (2,)),)),
    lambda: mark_cube(("a",), (((1, float("nan")), (2, 3)),)),
    lambda: nums(((1, 0), (1, 1))),
    lambda: credit(cpty=(1, .9), own=(1, 1.1)),
    lambda: credit(cpty=(.8, .9)),
])
def test_invalid_dimensions_nonfinite_and_survival(build):
    with pytest.raises(ValueError):
        build()


def test_identity_date_and_path_mismatches_rejected():
    raw = mark_cube(("a",), (((1, 2), (3, 4)),))
    with pytest.raises(ValueError, match="path identities"):
        other = ScenarioIdentity("test-run", "USD", "USD", "LGM", D[0], CLOCK, ("p1", "p0"))
        deflate_marks(raw, NumerairePaths(D, ((1, 1), (1, 1)), CLOCK, other.path_ids, other))
    with pytest.raises(ValueError, match="date/clock"):
        other = ScenarioIdentity("test-run", "USD", "USD", "LGM", D[0], "other", PATHS)
        compute_cva_dva(DeflatedExposureProfiles(D, (0, 1), (0, 0), (0, 0), "USD", "other", PATHS, other), credit())


def test_exposure_profiles_reject_currency_or_clock_outside_identity():
    with pytest.raises(ValueError, match="profile currency/clock"):
        ExposureProfiles(D, (0, 1), (0, 0), (0, 0), "EUR", CLOCK, PATHS, IDENTITY)
    with pytest.raises(ValueError, match="profile currency/clock"):
        DeflatedExposureProfiles(D, (0, 1), (0, 0), (0, 0), "USD", "other", PATHS, IDENTITY)
