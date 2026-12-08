"""Native ORE report publication for typed multi-trade simulation values."""
import csv
from datetime import date
import gzip
from io import StringIO

import numpy as np
import pytest

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments
from ingot.reports.ore_cube import (
    render_ore_cube_reports,
    render_ore_serialized_cube,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.validation.fast.ore_simulation_artifacts import (
    read_ore_npv_cube,
)


def _cube(values=(((20., 11., 0.), (20., -5., 0.)),
                  ((-10., -3., 0.), (-10., 8., 0.)))):
    dates = (date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1))
    identity = ScenarioIdentity("cube", "GBP", "GBP", "LGM", dates[0],
                                "ACT/365F", (0, 1))
    return DiscountedMarkCube(("A", "B"), dates, values, "GBP", "ACT/365F",
                              (0, 1), identity)


def test_multi_trade_report_preserves_order_and_netting():
    cube = _cube()
    raw, net = render_ore_cube_reports(cube, NettingAssignments(("A", "B"), ("N", "N")))
    raw_rows = list(csv.DictReader(StringIO(raw)))
    net_rows = list(csv.DictReader(StringIO(net)))
    assert [(r["#Id"], r["DateIndex"], r["Sample"]) for r in raw_rows[:4]] == [
        ("A", "0", "0"), ("B", "0", "0"), ("A", "1", "1"), ("A", "1", "2")]
    assert len(raw_rows) == 2 + 2 * 2 * 2
    assert [float(r["Value"]) for r in net_rows] == [10., 8., 3., 0., 0.]
    with pytest.raises(ValueError, match="identities"):
        render_ore_cube_reports(cube, NettingAssignments(("B", "A"), ("N", "N")))


def test_native_multi_trade_sparse_cube_roundtrips(tmp_path):
    cube = _cube()
    serialized = render_ore_serialized_cube(cube, scenario_generator_xml="<Simulation/>")
    path = tmp_path / "cube.csv.gz"
    path.write_bytes(gzip.compress(serialized.encode()))
    decoded = read_ore_npv_cube(path)
    assert decoded.ids == cube.trade_ids
    assert decoded.dates == cube.dates[1:]
    assert decoded.data_rows == 6
    np.testing.assert_array_equal(decoded.t0_values, [20., -10.])
    np.testing.assert_array_equal(decoded.values[..., 0], np.asarray(cube.values)[:, :, 1:].transpose(0, 2, 1))


def test_cube_rejects_marks_not_stored_at_native_precision():
    invalid = _cube((((20., 0.1, 0.), (20., -5., 0.)),
                     ((-10., -3., 0.), (-10., 8., 0.))))
    with pytest.raises(ValueError, match="stored float32"):
        render_ore_serialized_cube(invalid, scenario_generator_xml="<Simulation/>")


def test_native_depth_three_cube_signed_flow_roundtrip(tmp_path):
    from ingot.reports.ore_cube_flows import render_ore_cube_with_flows, render_ore_cube_flow_reports

    cube = _cube()
    flows = np.zeros((2, 2, 3, 2), dtype=np.float32)
    flows[0, 0, 1, 0] = 7.25
    flows[1, 1, 1, 1] = -4.5
    text = render_ore_cube_with_flows(cube, flows, scenario_generator_xml="<Simulation/>")
    path = tmp_path / "cube.csv.gz"
    path.write_bytes(gzip.compress(text.encode()))
    decoded = read_ore_npv_cube(path)
    assert decoded.values.shape == (2, 2, 2, 3)
    np.testing.assert_array_equal(decoded.values[..., 1:], flows[:, :, 1:].transpose(0, 2, 1, 3))
    raw, net = render_ore_cube_flow_reports(
        cube, NettingAssignments(("A", "B"), ("N", "N")), flows,
        netting_values={"N": np.asarray(cube.values).sum(axis=0)})
    raw_rows = list(csv.DictReader(StringIO(raw)))
    net_rows = list(csv.DictReader(StringIO(net)))
    assert len(raw_rows) == 2 + 2 * 2 * 2 * 3
    assert len(net_rows) == 1 + 2 * 2
    assert any(r["Depth"] == "2" and float(r["Value"]) == -4.5 for r in raw_rows)
    flows[1, 0, 1, 1] = 1.
    with pytest.raises(ValueError, match="signed float32"):
        render_ore_cube_with_flows(cube, flows, scenario_generator_xml="<Simulation/>")
