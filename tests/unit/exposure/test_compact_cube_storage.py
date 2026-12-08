"""Immutable numerical storage must not weaken cube identity contracts."""
from dataclasses import FrozenInstanceError, replace
from datetime import date
from hashlib import sha256
import pickle
import warnings

import numpy as np
import pytest

from ingot.exposure import DiscountedMarkCube, NumerairePaths, TradeMarkCube, deflate_marks
from ingot.exposure.array_storage import Float64Array
from ingot.scenario_identity import ScenarioIdentity

DATES = (date(2020, 1, 1), date(2020, 2, 1), date(2020, 3, 1))
IDS = ("bond", "swap")
PATHS = ("p2", "p0", "p1")
IDENTITY = ScenarioIdentity("cube", "EUR", "EUR", "LGM", DATES[0], "ACT/365F", PATHS)
SHAPE = (len(IDS), len(PATHS), len(DATES))


def raw(data):
    return TradeMarkCube(IDS, DATES, data, "EUR", "ACT/365F", PATHS, IDENTITY)


def test_noncontiguous_input_is_c_order_immutable_snapshot():
    source = np.arange(18, dtype=np.float64).reshape(3, 3, 2).transpose(2, 1, 0)
    assert not source.flags.c_contiguous
    expected = source.copy()
    cube = raw(source)
    view = np.asarray(cube.marks)
    assert isinstance(cube.marks, Float64Array)
    assert view.dtype == np.float64 and view.flags.c_contiguous
    assert view.nbytes == cube.marks.nbytes == 18 * 8
    assert not np.shares_memory(view, source)
    source[:] = -999
    np.testing.assert_array_equal(view, expected)
    with pytest.raises(ValueError, match="read-only"):
        view[0, 0, 0] = 5.
    for exposed in (view, cube.marks.array, cube.marks[0], cube.marks[:, :, 1:]):
        with pytest.raises(ValueError):
            exposed.setflags(write=True)
    # Changing the metadata of an exposed view cannot change the owner.
    exposed = np.asarray(cube.marks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            exposed.dtype = np.uint8
        except (AttributeError, TypeError):
            pass  # NumPy may forbid even local metadata mutation.
    assert cube.marks.shape == SHAPE
    np.testing.assert_array_equal(np.asarray(cube.marks), expected)
    with pytest.raises(FrozenInstanceError):
        cube.marks.shape = (18,)
    clone = pickle.loads(pickle.dumps(cube))
    assert clone == cube and hash(clone) == hash(cube)
    assert not np.asarray(clone.marks).flags.writeable


def test_equality_replace_hash_and_signed_zero_provenance_remain_distinct():
    first = np.zeros(SHAPE)
    second = first.copy()
    second[0, 0, 0] = -0.
    a, b = raw(first), raw(second)
    assert a == b and hash(a) == hash(b)  # Python float tuple semantics
    assert not np.signbit(a.marks[0, 0, 0]) and np.signbit(b.marks[0, 0, 0])
    assert sha256(np.asarray(a.marks, dtype=">f8").tobytes()).digest() != sha256(
        np.asarray(b.marks, dtype=">f8").tobytes()).digest()
    # Replacing metadata must not rebox or copy the immutable numerical payload.
    new_id = replace(IDENTITY, run_id="different")
    moved = replace(a, identity=new_id)
    assert moved != a and moved.marks is a.marks
    changed = replace(b, marks=np.ones(SHAPE))
    assert changed != b
    np.testing.assert_array_equal(changed.marks, 1.)
    with pytest.raises(ValueError, match="dimensions"):
        replace(a, marks=np.zeros((2, 3, 2)))
    with pytest.raises(ValueError, match="path_id"):
        replace(a, path_ids=tuple(reversed(PATHS)))


@pytest.mark.parametrize("data", [
    np.ones(SHAPE, dtype=complex) + 1j,
    np.full(SHAPE, np.inf), np.full(SHAPE, np.nan),
    np.ma.array(np.ones(SHAPE), mask=True),
])
def test_rejects_nonfinite_complex_and_masked_sources(data):
    with pytest.raises(ValueError):
        raw(data)


def test_numeraires_and_deflation_keep_identity_and_double_arithmetic():
    values = np.linspace(-3.5, 4.1, 18).reshape(SHAPE)
    num = np.array([[1., 1.2, .8], [1., 2.1, .9], [1., 1.7, 3.]])
    numeraires = NumerairePaths(DATES, num, "ACT/365F", PATHS, IDENTITY)
    expected = np.array([[[float(value) / float(num[p, d]) for d, value in enumerate(path)]
                          for p, path in enumerate(trade)] for trade in values])
    cube = raw(values)
    result = deflate_marks(cube, numeraires)
    assert isinstance(result, DiscountedMarkCube)
    assert result.identity == cube.identity
    assert result.values.shape == SHAPE
    np.testing.assert_array_equal(result.values, expected)
    with pytest.raises(ValueError, match="positive"):
        replace(numeraires, values=((1., 0., 1.), (1., 1., 1.), (1., 1., 1.)))
    with pytest.raises(ValueError, match="normalized"):
        replace(numeraires, values=((.8, 1., 1.), (1., 1., 1.), (1., 1., 1.)))


def test_compact_aggregation_preserves_scalar_reduction_and_pfe_exactly():
    from math import floor
    from ingot.exposure import NettingAssignments, aggregate_raw_exposures

    # Adversarial cancellation, large offsets, subnormal and signed zero
    # alongside differently ordered paths. Keep the exact original Python
    # scalar algorithm, including changes to sum across Python versions.
    ids = ("large", "tiny", "offset", "hedge")
    values = np.array([
        [[1e16, -1e16, 3.], [2e16, 1., -0.], [1e16, 1e16, 1e-300]],
        [[1., -1., -3.], [2., -2., +0.], [3., 2., -1e-300]],
        [[-1e16, 1e16, -0.], [-2e16, 1., -0.], [-1e16, -1e16, +0.]],
        [[-4., 8., 0.], [-3., -5., -0.], [9., 0., 1e-300]],
    ])
    cube = TradeMarkCube(ids, DATES, values, "EUR", "ACT/365F", PATHS, IDENTITY)
    labels = ("ns", "ns", "ns", "other")
    assignments = NettingAssignments(ids, labels)
    boxed = values.tolist()
    for q in (0., .5, .95, 1.):
        actual = aggregate_raw_exposures(cube, assignments, quantile=q)
        for net in ("ns", "other"):
            inds = [i for i, label in enumerate(labels) if label == net]
            marks = [[sum(boxed[i][p][d] for i in inds) for p in range(len(PATHS))]
                     for d in range(len(DATES))]
            expected = (
                tuple(sum(max(v, 0.) for v in row) / len(PATHS) for row in marks),
                tuple(sum(max(-v, 0.) for v in row) / len(PATHS) for row in marks),
                tuple(max(sorted(row)[floor(q*(len(PATHS)-1)+.5)], 0.) for row in marks),
            )
            for field, wanted in zip(("epe", "ene", "pfe"), expected, strict=True):
                assert tuple(v.hex() for v in getattr(actual[net], field)) == tuple(
                    v.hex() for v in wanted)


def test_native_precision_boundary_keeps_distinct_t0_and_future_storage():
    from ingot.adapters.report_inputs.minimal_setup_xva_reporting import _cube_at_ore_precision
    from ingot.adapters.scenario_inputs.exposure_swap_mark_run import store_native_swap_cube

    values = np.broadcast_to(np.array([1.123456789, -.123456789, .987654321]), SHAPE)
    cube = DiscountedMarkCube(IDS, DATES, values, "EUR", "ACT/365F", PATHS, IDENTITY)
    expected = values.astype(np.float32).astype(np.float64)
    swapped = store_native_swap_cube(cube)
    minimal = _cube_at_ore_precision(cube, use_double_precision_cubes=False)
    np.testing.assert_array_equal(swapped.values, expected)
    expected[:, :, 0] = values[:, :, 0]
    np.testing.assert_array_equal(minimal.values, expected)
    assert _cube_at_ore_precision(cube, use_double_precision_cubes=True) is cube
    with pytest.raises(TypeError, match="raw TradeMarkCube"):
        deflate_marks(cube, NumerairePaths(DATES, np.ones((3,3)), "ACT/365F", PATHS, IDENTITY))


def test_native_stored_float32_is_explicit_and_immutable():
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    source = np.linspace(-10., 10., 18).reshape(SHAPE).astype(np.float32)
    native = NativeStoredFloat32Array.from_values(source, SHAPE, name='native marks')
    widened = Float64Array.from_values(source, SHAPE, name='widened')
    assert native == widened and hash(native) == hash(widened)
    assert native.nbytes * 2 == widened.nbytes
    assert native.array.dtype == np.float32
    cube = DiscountedMarkCube(IDS, DATES, native, 'EUR', IDENTITY.day_counter, PATHS, IDENTITY)
    assert cube.values is native
    raw_cube = raw(native)
    assert type(raw_cube.marks) is Float64Array and raw_cube.marks.array.dtype == np.float64
    source[:] = -999
    np.testing.assert_array_equal(native.array, widened.array)
    with pytest.raises(ValueError):
        native.array.setflags(write=True)
    with pytest.raises(ValueError, match='explicit native-rounded'):
        NativeStoredFloat32Array.from_values(widened.array, SHAPE, name='native marks')
    assert pickle.loads(pickle.dumps(cube)) == cube
