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
