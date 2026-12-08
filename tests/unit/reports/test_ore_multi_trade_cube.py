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
