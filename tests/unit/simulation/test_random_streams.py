import numpy as np
import pytest

from ingot.simulation.random_streams import PCG64_STEP_FACTOR_PATH_V1, RandomStreamSpec


def test_replay_chunking_factor_order_and_existing_pcg64_sequence():
    spec = RandomStreamSpec(42, 3, ("IR:EUR", "FX:EUR/USD"), tuple(range(9)))
    full = spec.draws()
    assert full.shape == (3, 2, 9) and not full.flags.writeable
    assert np.array_equal(full, spec.draws())
    assert np.array_equal(full, np.concatenate((spec.draws(0, 3), spec.draws(3, 4), spec.draws(7, 2)), axis=2))
    expected = np.stack([np.random.Generator(np.random.PCG64(42)).standard_normal((2, 9))])
    assert np.array_equal(full[0], expected[0])
    assert spec.algorithm == PCG64_STEP_FACTOR_PATH_V1


def test_antithetic_pairs_and_odd_path_count():
    spec = RandomStreamSpec(7, 2, ("IR:EUR",), tuple(range(5)), antithetic=True)
    draws = spec.draws()
    assert np.array_equal(draws[:, :, 3:], -draws[:, :, :2])
    assert np.array_equal(draws[:, :, 4:], spec.draws(4, 1))


@pytest.mark.parametrize("changes", [
    {"algorithm": "SobolBrownianBridge"}, {"seed": -1}, {"steps": 0},
    {"factor_order": ("IR:EUR", "IR:EUR")}, {"path_ids": (0, 2)},
    {"factor_order": "IR:EUR"}, {"path_ids": (0, True)},
    {"antithetic": 1},
])
def test_invalid_stream_spec_fails_closed(changes):
    values = dict(seed=1, steps=2, factor_order=("IR:EUR",), path_ids=(0, 1))
    values.update(changes)
    with pytest.raises(ValueError):
        RandomStreamSpec(**values)


def test_chunk_bounds_and_gaussian_moments():
    spec = RandomStreamSpec(103, 1, ("IR:EUR",), tuple(range(10000)))
    with pytest.raises(ValueError):
        spec.draws(9999, 2)
    normals = spec.draws()[0, 0]
    assert abs(float(normals.mean())) < 0.03
    assert abs(float(normals.var()) - 1.0) < 0.05
