from math import exp
from csv import DictReader
from io import StringIO

import pytest

from ingot.exposure.cva_sensitivity import calculate_cva_spread_sensitivity


def test_hazard_and_spread_buckets_reuse_one_ordered_exposure_path_population():
    # Each column is one common path. Repricing the credit curve must not
    # resample, reorder, or change the exposure values used by CVA.
    dates = (0.0, 0.5, 1.0, 1.5, 2.0)
    path_ids = (11, 14, 19)
    exposure_paths = (
        (0.0, 0.0, 0.0),
        (80.0, 100.0, 120.0),
        (100.0, 120.0, 140.0),
        (90.0, 110.0, 130.0),
        (70.0, 90.0, 110.0),
    )
    kwargs = dict(
        dates=dates,
        exposure_paths=exposure_paths,
        path_ids=path_ids,
        survival_probability=lambda time: exp(-0.025 * time),
        discount_factor=lambda time: exp(-0.03 * time),
        recovery=0.4,
        tenors=(("1Y", 1.0), ("2Y", 2.0)),
    )
    result = calculate_cva_spread_sensitivity(**kwargs)
    repeat = calculate_cva_spread_sensitivity(**kwargs)

    assert result == repeat
    assert result.path_ids == path_ids
    assert result.base_cva > 0.0
    assert [row.tenor for row in result.buckets] == ["1Y", "2Y"]
    assert all(row.cva_hazard_delta > 0 for row in result.buckets)
    assert all(row.cva_per_spread > 0 for row in result.buckets)
    assert result.maximum_linear_residual < 1e-12
    assert result.hazard_jacobian[1][0] == 0.0
    from ingot.reports.cva_sensitivity import render_cva_spread_sensitivity

    rows = list(DictReader(StringIO(render_cva_spread_sensitivity("ConfiguredNet", result))))
    assert list(rows[0]) == [
        "#NettingSet", "Time", "CvaHazardRateSensitivity", "CvaSpreadSensitivity",
    ]
    assert len(rows) == 2
    assert {row["#NettingSet"] for row in rows} == {"ConfiguredNet"}


@pytest.mark.parametrize("change", [
    {"path_ids": (11, 11, 19)},
    {"exposure_paths": ((0.0, 0.0),)},
    {"tenors": (("2Y", 2.0), ("1Y", 1.0))},
])
def test_invalid_cva_path_or_bucket_identity_is_rejected(change):
    kwargs = dict(
        dates=(0.0, 0.5, 1.0, 1.5, 2.0),
        exposure_paths=((0.0, 0.0, 0.0),) * 5,
        path_ids=(11, 14, 19),
        survival_probability=lambda time: exp(-0.025 * time),
        discount_factor=lambda time: exp(-0.03 * time),
        recovery=0.4,
        tenors=(("1Y", 1.0), ("2Y", 2.0)),
    )
    kwargs.update(change)
    with pytest.raises(ValueError):
        calculate_cva_spread_sensitivity(**kwargs)
