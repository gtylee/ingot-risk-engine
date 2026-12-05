from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from ingot.validation.fast.ore_simulation_artifacts import (
    read_ore_aggregation_scenario_data,
    read_ore_npv_cube,
)


def _write_gzip(path: Path, lines: list[str]) -> None:
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))


def _npv_lines(rows: list[str] | None = None) -> list[str]:
    return [
        "# asof       : 2025-01-02",
        "# numIds     : 1",
        "# numDates   : 1",
        "# samples    : 2",
        "# depth      : 1",
        "# usesDblPrc : false",
        "# dates      : ",
        "# 2025-07-02",
        "# ids        : ",
        "# TradeA",
        "# scenGenDta : <Simulation><Parameters><Seed>7</Seed></Parameters></Simulation>",
        "#id,date,sample,depth,value",
        "0,0,0,0,1.25",
        *(rows if rows is not None else ["0,1,0,0,2.5"]),
    ]


def _scenario_lines(rows: list[str] | None = None) -> list[str]:
    return [
        "# dimDates   : 1",
        "# dimSamples : 2",
        "# keys       : 2",
        "# 0,EUR-EONIA",
        "# 2,",
        "#date,sample,key,value",
        *(rows if rows is not None else [
            "1,0,0,0.01", "1,0,1,1.0", "1,1,0,0.02", "1,1,1,1.1",
        ]),
    ]


def test_reads_sparse_float_npv_cube_and_preserves_zero_cells(tmp_path):
    path = tmp_path / "cube.csv.gz"
    _write_gzip(path, _npv_lines())

    cube = read_ore_npv_cube(path)

    assert cube.asof.isoformat() == "2025-01-02"
    assert [value.isoformat() for value in cube.dates] == ["2025-07-02"]
    assert cube.ids == ("TradeA",)
    assert cube.samples == 2 and cube.depth == 1
    assert cube.uses_double_precision is False
    assert cube.t0_values.tolist() == [1.25]
    assert cube.values.tolist() == [[[[2.5], [0.0]]]]
    assert cube.scenario_generator_xml is not None
    assert cube.values.flags.writeable is False


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["0,1,0,0,2.5", "0,1,0,0,3.5"], "strictly ordered"),
        (["0,1,0,0,2.5000001"], "float-backed"),
        (["0,1,2,0,2.5"], "sample, or sparse value is invalid"),
        (["0,1,0,0,0"], "sample, or sparse value is invalid"),
    ],
)
def test_rejects_invalid_sparse_npv_rows(tmp_path, rows, message):
    path = tmp_path / "cube.csv.gz"
    _write_gzip(path, _npv_lines(rows))

    with pytest.raises(ValueError, match=message):
        read_ore_npv_cube(path)


def test_reads_dense_aggregation_data_and_rejects_missing_or_duplicate_rows(tmp_path):
    path = tmp_path / "scenariodata.csv.gz"
    _write_gzip(path, _scenario_lines())

    data = read_ore_aggregation_scenario_data(path)
    assert data.keys == ((0, "EUR-EONIA"), (2, ""))
    assert data.values.tolist() == [[[0.01, 1.0], [0.02, 1.1]]]
    assert data.data_rows == 4

    _write_gzip(path, _scenario_lines(["1,0,0,0.01", "1,0,1,1.0", "1,1,0,0.02"]))
    with pytest.raises(ValueError, match="every date/sample/key"):
        read_ore_aggregation_scenario_data(path)

    _write_gzip(path, _scenario_lines([
        "1,0,0,0.01", "1,0,1,1.0", "1,0,1,1.1", "1,1,1,1.1",
    ]))
    with pytest.raises(ValueError, match="strictly ordered"):
        read_ore_aggregation_scenario_data(path)


def test_rejects_truncated_metadata_and_invalid_gzip(tmp_path):
    path = tmp_path / "cube.csv.gz"
    _write_gzip(path, _npv_lines()[:8])
    with pytest.raises(ValueError, match="truncated"):
        read_ore_npv_cube(path)

    path.write_bytes(b"\x1f\x8bgarbage")
    with pytest.raises(ValueError, match="gzip payload"):
        read_ore_npv_cube(path)
