"""Public cube values may share immutable path rows without dense assembly."""
from dataclasses import FrozenInstanceError, replace
from datetime import date
from hashlib import sha256
import pickle

import numpy as np
import pytest

from ingot.exposure import (
    BlockFloat64Array, Float64Array, DiscountedMarkCube, NumerairePaths,
    TradeMarkCube, deflate_marks,
)
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.incremental.audit import immutable_storage_bytes, source_identity
from ingot.market_graph.cache import stable_digest
from ingot.scenario_identity import ScenarioIdentity


IDS = ("first", "second")
PATHS = (2, 0, 1)
DATES = tuple(date(2025, i, 1) for i in range(1, 5))
SHAPE = (len(IDS), len(PATHS), len(DATES))
IDENTITY = ScenarioIdentity("block-test", "EUR", "EUR", "LGM",
                            DATES[0], "ACT/365F", PATHS)


def _dense(values):
    return Float64Array.from_values(values, values.shape, name="dense")


def _blocked(values, *, transpose=True):
    rows = tuple(_dense(row.T if transpose else row) for row in values)
    return BlockFloat64Array.from_rows(rows, transpose_rows=transpose)


def _raw(owner):
    return TradeMarkCube(IDS, DATES, owner, "EUR", "ACT/365F", PATHS, IDENTITY)


def _deflated(owner):
    return DiscountedMarkCube(IDS, DATES, owner, "EUR", "ACT/365F", PATHS, IDENTITY)


@pytest.mark.parametrize("transpose", [True, False])
def test_block_shape_immutable_shared_rows_and_explicit_array(transpose):
    original = np.linspace(-5., 6., np.prod(SHAPE)).reshape(SHAPE)
    original[0, 0, 0] = -0.
    expected = original.copy()
    owners = tuple(_dense(row.T if transpose else row) for row in original)
    block = BlockFloat64Array.from_rows(owners, transpose_rows=transpose)

    assert block.rows == owners and all(block.row_owner(i) is owners[i] for i in range(len(IDS)))
    assert block.shape == SHAPE and block.dtype == np.dtype(np.float64)
    assert block.nbytes == expected.nbytes and len(block) == len(IDS)
    original[:] = -999.
    for i, row in enumerate(block):
        np.testing.assert_array_equal(row, expected[i])
        assert np.shares_memory(row, owners[i].array)
        assert row.flags.writeable is False
        with pytest.raises(ValueError):
            row.setflags(write=True)
    assert block.row_owner(-1) is owners[-1]
    assert np.shares_memory(block[0], block.row(0))
    assert block[1, 1, 2] == expected[1, 1, 2]
    np.testing.assert_array_equal(block[0, :, 1:], expected[0, :, 1:])
    np.testing.assert_array_equal(block[:, 1, ...], expected[:, 1, ...])
    # NumPy moves advanced dimensions differently when an earlier scalar
    # index precedes a separating slice; preserve full cube indexing.
    np.testing.assert_array_equal(block[1, :, [1, 2]], expected[1, :, [1, 2]])
    np.testing.assert_array_equal(block[1, [0, 1], [2, 3]], expected[1, [0, 1], [2, 3]])

    a, b = block.array, block.array
    assert not np.shares_memory(a, b) and not np.shares_memory(a, owners[0].array)
    for view in (a, b, np.asarray(block)):
        assert view.flags.c_contiguous and not view.flags.writeable
        assert view.tobytes() == expected.tobytes()
        with pytest.raises(ValueError):
            view.setflags(write=True)
    # Metadata edits on returned views do not mutate the owner layout.
    row = block.row(0)
    view = row.reshape(row.size) if row.flags.c_contiguous else row.T.reshape(row.size)
    assert view.size == len(PATHS) * len(DATES)
    assert block.row(0).shape == (len(PATHS), len(DATES))
    with pytest.raises(FrozenInstanceError):
        block.rows = ()
    with pytest.raises(TypeError, match="integer"):
        block.row(True)
    with pytest.raises(ValueError, match="no-copy dense"):
        block.__array__(copy=False)
    independently_writable = np.array(block, copy=True)
    independently_writable[:] = 99.
    np.testing.assert_array_equal(block.array, expected)


def test_numeric_hash_and_exact_fingerprint_are_representation_independent(monkeypatch):
    values = np.arange(np.prod(SHAPE), dtype=np.float64).reshape(SHAPE)
    values[0, 0, 0] = -0.
    dense, block, ordinary = _dense(values), _blocked(values), _blocked(values, transpose=False)
    positive_zero = values.copy()
    positive_zero[0, 0, 0] = +0.
    positive = _blocked(positive_zero)
    rounded = NativeStoredFloat32Array.from_values(values.astype(np.float32), SHAPE, name="float32")
    expected_payload = sha256(values.tobytes()).hexdigest()
    expected_value_digest = stable_digest(dense)
    expected_cube_digest = stable_digest(_raw(dense))
    expected_nested = stable_digest({"arché": ("α", _raw(dense)), "z": [dense, 1.]})
    expected_key = stable_digest({dense: "numeric key", "x": 1})

    def no_dense(_):
        raise AssertionError("blocked comparison/hash/digest must not materialize dense data")
    monkeypatch.setattr(BlockFloat64Array, "array", property(no_dense))

    assert block == dense == ordinary == positive == rounded
    assert dense == block and ordinary == block
    assert len({hash(block), hash(dense), hash(ordinary), hash(positive), hash(rounded)}) == 1
    assert block.payload_fingerprint == ordinary.payload_fingerprint == dense.payload_fingerprint == expected_payload
    assert block.payload_fingerprint != positive.payload_fingerprint
    assert stable_digest(block) == stable_digest(ordinary) == expected_value_digest
    assert stable_digest(_raw(block)) == expected_cube_digest
    assert source_identity(_raw(block)) == source_identity(_raw(dense))
    assert stable_digest({"arché": ("α", _raw(block)), "z": [block, 1.]}) == expected_nested
    assert stable_digest({block: "numeric key", "x": 1}) == expected_key
    assert stable_digest(positive) != expected_value_digest
    changed_order = BlockFloat64Array.from_rows(block.rows[::-1], transpose_rows=True)
    assert changed_order != block and changed_order.payload_fingerprint != expected_payload


@pytest.mark.parametrize("transpose", [True, False])
def test_public_cubes_preserve_block_owners_and_deflate_rowwise(transpose, monkeypatch):
    values = np.linspace(-20., 37., np.prod(SHAPE)).reshape(SHAPE)
    values[0, 0, 0] = -0.
    owner = _blocked(values, transpose=transpose)
    raw_block, raw_dense = _raw(owner), _raw(_dense(values))
    numeraire = NumerairePaths(
        dates=DATES,
        values=np.array([[1., .9, 1.1, 2.], [1., 1.3, 1.9, .5], [1., 2.1, .3, 1.4]]),
        clock_id=IDENTITY.day_counter, path_ids=PATHS, identity=IDENTITY,
    )
    expected = deflate_marks(raw_dense, numeraire)

    def no_dense(_):
        raise AssertionError("public cube deflation must use immutable rows")
    monkeypatch.setattr(BlockFloat64Array, "array", property(no_dense))

    assert raw_block.marks is owner
    assert raw_block == raw_dense
    actual = deflate_marks(raw_block, numeraire)
    assert isinstance(actual.values, BlockFloat64Array)
    assert actual.values.transpose_rows is transpose
    assert actual == expected
    assert actual.values.payload_fingerprint == expected.values.payload_fingerprint
    assert all(actual.values.row_owner(i) is not raw_block.marks.row_owner(i) for i in range(len(IDS)))
    moved = replace(raw_block, identity=replace(IDENTITY, run_id="changed"))
    assert moved.marks is raw_block.marks and moved != raw_block
    with pytest.raises(ValueError, match="dimensions"):
        replace(raw_block, marks=BlockFloat64Array.from_rows((raw_block.marks.row_owner(0),)))
    with pytest.raises(ValueError, match="dimensions"):
        replace(actual, values=BlockFloat64Array.from_rows((actual.values.row_owner(0),)))
    assert _deflated(actual.values).values is actual.values
    cloned = pickle.loads(pickle.dumps(actual))
    assert cloned == actual and hash(cloned) == hash(actual)
    with pytest.raises(ValueError):
        cloned.values.row(0).setflags(write=True)


def test_block_rejects_mutable_or_misaligned_rows():
    good = _dense(np.ones((3, 4)))
    wrong_shape = _dense(np.ones((3, 5)))
    native = NativeStoredFloat32Array.from_values(np.ones((3, 4), dtype=np.float32),
                                                 (3, 4), name="native")
    for rows in ((), (np.ones((3, 4)),), (native,), (_dense(np.ones(4)),)):
        with pytest.raises(TypeError, match="immutable float64 matrix"):
            BlockFloat64Array.from_rows(rows)
    with pytest.raises(ValueError, match="row dimensions"):
        BlockFloat64Array.from_rows((good, wrong_shape))
    with pytest.raises(TypeError, match="orientation"):
        BlockFloat64Array.from_rows((good,), transpose_rows=1)


def test_storage_budget_counts_shared_rows_once_and_no_generation_chain(monkeypatch):
    rng = np.random.default_rng(123)
    shape = (24, 128, 64)
    owners = tuple(_dense(rng.random(shape[1:]).T) for _ in range(shape[0]))
    old = BlockFloat64Array.from_rows(owners, transpose_rows=True)
    changed_owner = _dense(owners[-1].array + 1.)
    new = BlockFloat64Array.from_rows(owners[:-1] + (changed_owner,), transpose_rows=True)

    monkeypatch.setattr(BlockFloat64Array, "array", property(
        lambda _: pytest.fail("accounting and row hash must not assemble dense blocks")))
    assert old.nbytes == new.nbytes == np.prod(shape) * 8
    old_bytes = immutable_storage_bytes(old)
    rows_bytes = immutable_storage_bytes(owners)
    # The block is an O(trades) row-reference shell; all raw book rows
    # and their bytes are already present in the trusted pricing owners.
    assert immutable_storage_bytes(owners, old) - rows_bytes < 4096
    both = immutable_storage_bytes(old, new)
    assert changed_owner.nbytes <= both - old_bytes < changed_owner.nbytes + 4096
    assert all(old.row_owner(i) is new.row_owner(i) for i in range(shape[0]-1))
    assert old.row_owner(-1) is owners[-1] and new.row_owner(-1) is changed_owner
    assert old.payload_fingerprint != new.payload_fingerprint
    assert not hasattr(new, "_buffer")


def test_dense_aggregation_keeps_contiguous_gather_and_block_uses_row_views(monkeypatch):
    from ingot.exposure import NettingAssignments, aggregate_raw_exposures
    from ingot.exposure import aggregation

    # Near offset, odd path order and large cancellation must preserve the
    # shared ordered sum rather than change the reduction for performance.
    values = np.array([
        [[1e16, -3., .1, -0.], [7., -1e16, 3., 1.], [-.5, 2., -3., 0.]],
        [[-1e16, 2., -.2, 0.], [-6., 1e16, -2., -1.], [.4, -1., 2., -0.]],
    ], dtype=np.float64)
    dense = _raw(_dense(values))
    block = _raw(_blocked(values))
    assignment = NettingAssignments(IDS, ("net", "net"))

    def fail(*_args, **_kwargs):
        pytest.fail("aggregation selected the wrong storage strategy")

    with monkeypatch.context() as patch:
        patch.setattr(aggregation, "exposure_profile_float64_rows", fail)
        expected = aggregate_raw_exposures(dense, assignment, quantile=.95)

    with monkeypatch.context() as patch:
        patch.setattr(aggregation, "exposure_profile_float64_dense", fail)
        patch.setattr(BlockFloat64Array, "array", property(fail))
        actual = aggregate_raw_exposures(block, assignment, quantile=.95)

    assert actual == expected
    assert stable_digest(actual) == stable_digest(expected)
