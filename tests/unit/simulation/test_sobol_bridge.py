
from tests.fixtures.test_source_roots import NATIVE_ROOT
from dataclasses import replace
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.ore_definitions import parse_simulation_xml
from ingot.simulation.sobol_bridge import SobolBridgeStream
from ingot.adapters.model_inputs.sobol_bridge import sobol_bridge_from_ore_parameters


def _stream():
    return SobolBridgeStream(42, (0.0, .5, 1.0, 1.5),
                             ("IR:EUR", "IR:GBP", "FX:GBPEUR"),
                             tuple(range(4)), "domestic_cross_asset")


def _minimal_parameters():
    source = NATIVE_ROOT / 'Examples/MinimalSetup/Input/simulation.xml'
    root = ET.parse(source).getroot()
    params = root.find("Parameters")
    assert params is not None
    # Normalize two pinned ORE aliases which the maintained XML reader does
    # not accept: EUR=TARGET and GBP=UnitedKingdom (calendarparser.cpp).
    # The legacy Scenario field does not affect the random stream.
    params.remove(params.find("Scenario"))
    params.find("Calendar").text = "TARGET,UK"
    fragment = ET.Element("Simulation")
    fragment.append(params)
    return parse_simulation_xml(fragment, valuation_date=date(2016, 2, 5)).parameters


def test_seed_replay_chunking_and_independent_ql_step_factor_order():
    stream = _stream()
    draws = stream.draws()
    assert draws.shape == (3, 3, 4)
    assert not draws.flags.writeable
    np.testing.assert_array_equal(draws, stream.draws())
    np.testing.assert_array_equal(draws[:, :, 1:3], stream.draws(1, 2))
    independent = ql.SobolBrownianGenerator(
        3, 3, ql.SobolBrownianGenerator.Steps, 42, ql.SobolRsg.JoeKuoD7)
    vector = ql.DoubleVector(3)
    for path in range(4):
        independent.nextPath()
        for step in range(3):
            independent.nextStep(vector)
            np.testing.assert_array_equal(draws[step, :, path], list(vector))
    assert np.all(draws[:, :, 0] == 0.0)
    assert np.any(draws[:, :, 1] != 0.0)
    assert draws[0, :, 1] == pytest.approx(
        [-0.16130173607108403, 0.16130173607108403, 0.16130173607108403])
    # QL 1.44's initial JoeKuoD7 samples are invariant across these seed
    # values; compare the adapter to QL rather than assuming scrambling.
    np.testing.assert_array_equal(draws, replace(stream, seed=43).draws())


def test_actual_minimal_setup_settings_bind_resolved_observation_grid():
    parameters = _minimal_parameters()
    assert parameters is not None
    stream = sobol_bridge_from_ore_parameters(
        parameters, factor_order=("IR:EUR", "IR:GBP", "FX:GBPEUR"),
        process_role="domestic_cross_asset")
    assert parameters.sequence == "SobolBrownianBridge"
    assert parameters.ordering == "Steps"
    assert parameters.direction_integers == "JoeKuoD7"
    assert stream.seed == 42 and len(stream.path_ids) == 1000
    assert stream.model_times == parameters.date_grid.model_times
    assert stream.draws(0, 2).shape == (len(parameters.date_grid.dates) - 1, 3, 2)


def test_unsupported_settings_and_distinct_process_roles_fail_closed():
    params = _minimal_parameters()
    assert params is not None
    for modified in (
        replace(params, sequence="Sobol"),
        replace(params, ordering="Diagonal"),
        replace(params, direction_integers="Jaeckel"),
        replace(params, time_steps_per_year=12),
        replace(params, mpor_mode="StickyDate"),
        replace(params, discretization="Euler"),
    ):
        with pytest.raises(ValueError):
            sobol_bridge_from_ore_parameters(
                modified, factor_order=("IR:EUR",), process_role="lgm")
    with pytest.raises(ValueError, match="process role"):
        replace(_stream(), process_role="generic")
    with pytest.raises(ValueError, match="factor order"):
        replace(_stream(), factor_order=("IR:EUR", "IR:EUR"))
    with pytest.raises(ValueError, match="path chunk"):
        _stream().draws(4, 1)


@pytest.mark.parametrize("steps,retained,full,paths,seed", [
    (1, 1, 1, 8, 0),
    (7, 3, 3, 19, 42),
    (13, 3, 5, 23, 17),
    (23, 5, 9, 31, 2027),
    (242, 9, 9, 17, 147),
    (7, 3, 4, 12, 2**32 - 1),
])
def test_whole_sequence_transport_exact_native_order_prefix_and_path_windows(
    steps, retained, full, paths, seed,
):
    labels = tuple(f"factor:{i}" for i in range(full))
    # Deliberately non-uniform process times. ORE's SobolBrownianGenerator
    # uses the number of time steps for its bridge, regardless of grid
    # spacing; the original grid still participates in stream identity.
    times = tuple(float(i*i) / 365. for i in range(steps + 1))
    stream = SobolBridgeStream(seed, times, labels[:retained], tuple(range(paths)),
                               "lgm", full_factor_order=labels)

    # Independent pinned native per-step QL reference, before dropping any
    # trailing factors. Comparing float64 bits enforces signed-zero equality.
    native = ql.SobolBrownianGenerator(
        full, steps, ql.SobolBrownianGenerator.Steps, seed, ql.SobolRsg.JoeKuoD7)
    vector = ql.DoubleVector(full)
    expected = np.empty((steps, retained, paths), dtype=np.float64)
    for p in range(paths):
        native.nextPath()
        for step in range(steps):
            native.nextStep(vector)
            expected[step, :, p] = list(vector)[:retained]
    actual = stream.draws()
    assert actual.dtype == np.float64 and actual.shape == expected.shape
    assert actual.flags.c_contiguous and not actual.flags.writeable
    assert stream.algorithm == "ql-sobol-bridge-steps-joekuo-d7-v1"
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    # Check both explicit windows and the default tail width. In particular
    # a nonzero start must replay the same initial Sobol sequence, not reseed.
    for start, count in ((0, 1), (1, 2), (paths - 3, 3)):
        window = stream.draws(start, count)
        assert not window.flags.writeable and window.flags.c_contiguous
        np.testing.assert_array_equal(window.view(np.uint64),
                                      expected[:, :, start:start+count].view(np.uint64))
    np.testing.assert_array_equal(stream.draws(paths - 2).view(np.uint64),
                                  expected[:, :, -2:].view(np.uint64))


@pytest.mark.parametrize("width", [127, 257])
def test_forward_cursor_exact_uneven_slabs_and_full_source_factor_dimension(width):
    labels = tuple(f"factor:{i}" for i in range(9))
    stream = SobolBridgeStream(2027, tuple(i*i/365 for i in range(14)),
        labels[:5], tuple(range(1025)), "lgm", full_factor_order=labels)
    expected = stream.draws()
    cursor = stream.cursor()
    for start in range(0, len(stream.path_ids), width):
        stop = min(start+width, len(stream.path_ids))
        assert cursor.next_path == start
        slab = cursor.draws(path_count=stop-start)
        assert slab.shape == (13, 5, stop-start)
        assert not slab.flags.writeable and slab.flags.c_contiguous
        np.testing.assert_array_equal(slab.view(np.uint64), expected[:, :, start:stop].view(np.uint64))
        assert cursor.next_path == stop
    with pytest.raises(ValueError, match="path chunk"):
        cursor.draws()
    with pytest.raises(ValueError, match="cannot rewind"):
        cursor.draws(0, 1)
    # The full source remains immutable and random access is unchanged.
    np.testing.assert_array_equal(stream.draws(127, 257).view(np.uint64),
                                  expected[:, :, 127:384].view(np.uint64))


def test_cursor_forward_skips_independent_cursors_and_validation_does_not_consume_paths():
    stream = replace(_stream(), path_ids=tuple(range(1001)))
    cursor = stream.cursor()
    other = stream.cursor()
    for start, count in ((-1, 2), (True, 2), (0, True), (0, 0), (0, 1.5), (1000, 2)):
        with pytest.raises(ValueError, match="path chunk"):
            cursor.draws(start, count)
        assert cursor.next_path == 0
    expected = stream.draws(127, 257)
    actual = cursor.draws(127, 257)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert cursor.next_path == 384 and other.next_path == 0
    with pytest.raises(ValueError, match="cannot rewind"):
        cursor.draws(383, 2)
    assert cursor.next_path == 384
    np.testing.assert_array_equal(cursor.draws(500).view(np.uint64), stream.draws(500).view(np.uint64))
    np.testing.assert_array_equal(other.draws(127, 257).view(np.uint64), expected.view(np.uint64))
    assert cursor.next_path == 1001
    assert other.next_path == 384
    with pytest.raises(ValueError, match="path chunk"):
        stream.draws(None, 1)


@pytest.mark.parametrize("width", [127, 257])
def test_forward_cursor_actual_minimal_setup_source_grid_exact(width):
    parameters = _minimal_parameters()
    stream = sobol_bridge_from_ore_parameters(
        parameters, factor_order=("IR:EUR", "IR:GBP", "FX:GBPEUR"),
        process_role="domestic_cross_asset")
    # Real configured path count is 1000 and therefore has a nonempty tail.
    expected = stream.draws()
    cursor = stream.cursor()
    for start in range(0, len(stream.path_ids), width):
        stop = min(start + width, len(stream.path_ids))
        slab = cursor.draws(start, stop-start)
        np.testing.assert_array_equal(slab.view(np.uint64), expected[:, :, start:stop].view(np.uint64))
        assert cursor.next_path == stop


def test_cursor_calls_native_sequence_once_per_consumed_global_sample(monkeypatch):
    original_generator = ql.InvCumulativeSobolGaussianRsg
    original_bridge = ql.BrownianBridge
    calls = {"generator": 0, "bridge": 0, "sequence": 0}

    class CountedGenerator:
        def __init__(self, *args):
            calls["generator"] += 1
            self.native = original_generator(*args)

        def nextSequence(self):
            calls["sequence"] += 1
            return self.native.nextSequence()

    def counted_bridge(*args):
        calls["bridge"] += 1
        return original_bridge(*args)

    monkeypatch.setattr(ql, "InvCumulativeSobolGaussianRsg", CountedGenerator)
    monkeypatch.setattr(ql, "BrownianBridge", counted_bridge)
    stream = replace(_stream(), path_ids=tuple(range(517)))
    cursor = stream.cursor()
    assert calls == {"generator": 0, "bridge": 0, "sequence": 0}
    cursor.draws(11, 127)
    cursor.draws(path_count=257)
    cursor.draws()
    assert cursor.next_path == 517
    assert calls == {"generator": 1, "bridge": 1, "sequence": 517}
    # Random access still deliberately replays from seed after cursor use.
    stream.draws(512, 5)
    assert calls == {"generator": 2, "bridge": 2, "sequence": 1034}


def _actual_ccs_stream():
    from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model

    raw = (NATIVE_ROOT / "Examples/Exposure/Input/simulation_ccs.xml").read_bytes()
    parsed = parse_ore_simulation_model(raw)
    params = ET.fromstring(raw).find("Parameters")
    # Same pinned calendar aliases as the corresponding ORE process, not a
    # simplified regular-time substitute for the 242 dated source steps.
    params.find("Calendar").text = "TARGET,US,UK,CHF"
    fragment = ET.Element("Simulation")
    fragment.append(params)
    parameters = parse_simulation_xml(fragment, valuation_date=date(2016, 2, 5)).parameters
    stream = sobol_bridge_from_ore_parameters(parameters,
        factor_order=parsed.cross_asset.factor_order, process_role="domestic_cross_asset")
    assert len(stream.factor_order) == 9 and len(stream.model_times) == 243
    assert len(stream.path_ids) == parsed.process.samples == 1000
    assert stream.seed == parsed.process.seed == 42
    return stream


@pytest.mark.parametrize("width", [127, 257])
def test_forward_cursor_real_ccs_nine_factor_monthly_grid_exact(width):
    stream = _actual_ccs_stream()
    expected = stream.draws()
    cursor = stream.cursor()
    for start in range(0, len(stream.path_ids), width):
        stop = min(start+width, len(stream.path_ids))
        actual = cursor.draws(start, stop-start)
        np.testing.assert_array_equal(actual.view(np.uint64), expected[:, :, start:stop].view(np.uint64))
    assert cursor.next_path == 1000
