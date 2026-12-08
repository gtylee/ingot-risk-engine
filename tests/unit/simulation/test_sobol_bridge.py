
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
