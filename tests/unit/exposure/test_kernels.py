from datetime import date

import pytest

from ingot.exposure import (
    CreditInputs, ExposureProfiles, NettingAssignments, NumerairePaths,
    TradeMarkCube, aggregate_exposures, compute_cva_dva, deflate_marks,
)


D = (date(2025, 1, 1), date(2026, 1, 1))


def test_net_before_positive_negative_expectation_and_pfe():
    # Trade A and B offset pathwise, so netting leaves zero exposure.
    raw = TradeMarkCube(("a", "b"), D,
        (((10, 10), (-10, -10)), ((-10, -10), (10, 10))))
    discounted = deflate_marks(raw, NumerairePaths(D, ((1, 1), (1, 1))))
    profile = aggregate_exposures(discounted, NettingAssignments(("a", "b"), ("n", "n"))) ["n"]
    assert profile.epe == (0, 0)
    assert profile.ene == (0, 0)
    assert profile.pfe == (0, 0)


def test_exposure_sign_reversal_swaps_epe_and_ene():
    cube = TradeMarkCube(("a",), D, (((2, -4), (6, -2)),))
    profile = aggregate_exposures(deflate_marks(cube, NumerairePaths(D, ((1, 1), (1, 1)))),
        NettingAssignments(("a",), ("n",))) ["n"]
    assert profile.epe == (4, 0)
    assert profile.ene == (0, 3)


def test_numeraire_division_once_and_pfe_quantile_convention():
    cube = TradeMarkCube(("a",), D, (((2, 8), (6, 4)),))
    discounted = deflate_marks(cube, NumerairePaths(D, ((2, 2), (2, 2))))
    profile = aggregate_exposures(discounted, NettingAssignments(("a",), ("n",)), quantile=.5)["n"]
    assert discounted.values == (((1, 4), (3, 2)),)
    assert profile.epe == (2, 3)
    assert profile.pfe == (3, 4)  # floor(q*(n-1)+0.5), then positive part


def test_cva_dva_endpoint_exact_values_and_recovery_one():
    profiles = ExposureProfiles(D, (0, 10), (0, 4), (0, 0))
    credit = CreditInputs(D, (1, .8), (1, .5), .4, .25)
    result = compute_cva_dva(profiles, credit, (1, .9))
    assert result.cva == pytest.approx(1.08)
    assert result.dva == pytest.approx(1.35)
    full_recovery = CreditInputs(D, (1, .8), (1, .5), 1, 1)
    assert compute_cva_dva(profiles, full_recovery, (1, .9)).cva == 0
    assert compute_cva_dva(profiles, full_recovery, (1, .9)).dva == 0


def test_zero_hazard_or_exposure_produces_zero_xva():
    no_default = CreditInputs(D, (1, 1), (1, 1), .4, .4)
    profile = ExposureProfiles(D, (0, 10), (0, 4), (0, 0))
    result = compute_cva_dva(profile, no_default, (1, 1))
    assert (result.cva, result.dva) == (0, 0)
    no_exposure = ExposureProfiles(D, (0, 0), (0, 0), (0, 0))
    credit = CreditInputs(D, (1, .7), (1, .6), .4, .4)
    result = compute_cva_dva(no_exposure, credit, (1, 1))
    assert (result.cva, result.dva) == (0, 0)


@pytest.mark.parametrize("make", [
    lambda: TradeMarkCube(("a",), D, (((1,), (2,)),)),
    lambda: TradeMarkCube(("a",), D, (((1, float("nan")),),)),
    lambda: NumerairePaths(D, ((1, 0),)),
    lambda: CreditInputs(D, (1, .9), (1, 1.1), .4, .4),
    lambda: CreditInputs(D, (.8, .9), (1, 1), .4, .4),
])
def test_invalid_dimensions_nonfinite_and_survival(make):
    with pytest.raises(ValueError):
        make()


def test_date_mismatch_rejected():
    cube = TradeMarkCube(("a",), D, (((1, 2),),))
    with pytest.raises(ValueError, match="dates"):
        deflate_marks(cube, NumerairePaths((date(2025, 1, 1), date(2026, 2, 1)), ((1, 1),)))
