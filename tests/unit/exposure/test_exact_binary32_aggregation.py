"""The binary32 fast path must be a proof, not a tolerance relaxation."""
from datetime import date, timedelta
from math import floor

import numpy as np
import pytest

from ingot.exposure import DiscountedMarkCube, NettingAssignments, aggregate_exposures
from ingot.exposure.aggregation import exact_binary32_dates
from ingot.exposure import aggregation as aggregation_module, kernels as kernels_module
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.scenario_identity import ScenarioIdentity


def _cube(values):
    ntrades, npaths, ndates = values.shape
    ids = tuple(f"trade-{i}" for i in range(ntrades))
    dates = tuple(date(2024, 1, 1) + timedelta(days=i) for i in range(ndates))
    paths = tuple(reversed(range(npaths)))
    identity = ScenarioIdentity("stored-float32", "GBP", "GBP", "LGM", dates[0], "ACT/365F", paths)
    owner = NativeStoredFloat32Array.from_values(values, values.shape, name="stored marks")
    return DiscountedMarkCube(ids, dates, owner, "GBP", identity.day_counter, paths, identity)


def _expected(values, labels, quantile):
    npaths, ndates = values.shape[1:]
    rank = floor(quantile * (npaths - 1) + .5)
    for label in dict.fromkeys(labels):
        inds = [i for i, name in enumerate(labels) if name == label]
        rows = [[sum(float(values[i,p,d]) for i in inds) for p in range(npaths)]
                for d in range(ndates)]
        yield label, (tuple(sum(max(x,0.) for x in row)/npaths for row in rows),
                      tuple(sum(max(-x,0.) for x in row)/npaths for row in rows),
                      tuple(max(sorted(row)[rank],0.) for row in rows))


def test_exact_dyadic_bound_includes_subnormal_and_zero_but_rejects_wide_span():
    smallest = np.nextafter(np.float32(0), np.float32(1))
    values = np.ones((3, 4, 6), dtype=np.float32)
    values[0, 0, 0] = 2.**25  # 25 + 24 + ceil(log2(12)) = 53
    values[0, 0, 1] = 2.**26  # must fall back
    values[:, :, 2] = 0.
    values[1, :, 2] = -0.
    values[:, :, 3] = smallest
    values[0, 0, 3] = np.finfo(np.float32).tiny  # exponent span 23
    values[0, 0, 4] = smallest  # very wide exponent span
    values[:, :, 5] = np.finfo(np.float32).max
    assert exact_binary32_dates(values).tolist() == [True, False, True, True, False, True]
    assert not exact_binary32_dates(values.astype(np.float64)).any()
    for bad in (np.inf, -np.inf, np.nan):
        nonfinite = values.copy()
        nonfinite[0,0,0] = bad
        assert not exact_binary32_dates(nonfinite)[0]
        with pytest.raises(ValueError, match="finite"):
            _cube(nonfinite)


def test_batch_budget_is_per_net_and_output_does_not_depend_on_block_width(monkeypatch):
    batch = aggregation_module.native_float32_date_batch
    assert batch(84, 2048) == 16 and batch(1000, 128) == 16
    # 100k-path nets no longer imply a fixed 16-date cube copy.
    assert batch(1, 100_000) == 13
    assert batch(10, 100_000) == 3
    assert batch(100, 100_000) == 1  # even a single date exceeds the budget

    rng = np.random.default_rng(155)
    values = rng.normal(size=(6, 19, 35)).astype(np.float32)
    values[0, 0, 17] = 2.**100  # preserve an uncertifiable date under rechunking
    cube = _cube(values)
    labels = ("a", "b", "a", "c", "a", "c")
    assignments = NettingAssignments(cube.trade_ids, labels)
    normal = aggregate_exposures(cube, assignments)
    monkeypatch.setattr(aggregation_module, "_TEMPORARY_BUDGET_BYTES", 4000)
    seen = []
    original = kernels_module.exposure_profile_block

    def record(block, quantile):
        seen.append(block.shape)
        return original(block, quantile)

    monkeypatch.setattr(kernels_module, "exposure_profile_block", record)
    reduced = aggregate_exposures(cube, assignments)
    assert set(size for size, _, _ in seen) == {1, 2, 3}
    assert all(width <= batch(trades, paths) for trades, paths, width in seen)
    assert max(width for trades, _, width in seen if trades == 1) == 4
    assert max(width for trades, _, width in seen if trades == 2) == 3
    assert max(width for trades, _, width in seen if trades == 3) == 2
    for net, profile in normal.items():
        for field in ("epe", "ene", "pfe"):
            assert tuple(x.hex() for x in getattr(profile, field)) == tuple(
                x.hex() for x in getattr(reduced[net], field))


@pytest.mark.parametrize("quantile", [0., .1, .5, .95, 1.])
def test_public_fast_and_fallback_dates_are_bitwise_ordered_trade_and_net_profiles(quantile):
    rng = np.random.default_rng(99)
    shape = (6, 19, 35)
    values = (rng.uniform(.5, 1., shape) * rng.choice((-1.,1.), shape)).astype(np.float32)
    values = np.ldexp(values, rng.integers(-5, 4, size=shape)).astype(np.float32)
    values[:, :, 0] = -0.
    values[:, :, 15] = np.nextafter(np.float32(0), np.float32(1))
    values[::2, :, 15] *= -1.
    values[:, :, 16] = np.finfo(np.float32).max
    values[::2, :, 16] *= -1.
    # One unsafe date on each side of a block boundary. The tiny middle
    # term is deliberately surrounded by much larger cancelling terms.
    for d in (14, 17, 34):
        values[0, :, d] = 2.**100
        values[2, :, d] = rng.choice((-1.,0.,1.), shape[1])
        values[4, :, d] = -2.**100
    # Duplicate ranks and signed zero in one net.
    values[1, :, 17] = rng.choice((-0.,0.,7.,-7.), shape[1])
    cube = _cube(values)
    for labels in (("offset", "singleton", "offset", "pair", "offset", "pair"), cube.trade_ids):
        expected = dict(_expected(values, labels, quantile))
        actual = aggregate_exposures(cube, NettingAssignments(cube.trade_ids, labels), quantile=quantile)
        assert tuple(actual) == tuple(expected)
        for label, profiles in actual.items():
            assert profiles.identity == cube.identity
            for field, scalar in zip(("epe", "ene", "pfe"), expected[label], strict=True):
                # Hex checks retain exact output bits, including zero sign.
                assert tuple(x.hex() for x in getattr(profiles, field)) == tuple(x.hex() for x in scalar)
