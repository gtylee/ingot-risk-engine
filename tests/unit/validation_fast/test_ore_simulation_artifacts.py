from __future__ import annotations

import csv
import gzip
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from ingot.exposure.kernels import DiscountedMarkCube
from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, NpvCubeReportValues, ReportMatrix,
    render_aggregation_scenario_data_report, render_npv_cube_report,
    stream_aggregation_scenario_data_report,
)
from ingot.adapters.report_inputs.minimal_setup_xva_joint import render_minimal_setup_joint_cubes
from ingot.scenario_identity import ScenarioIdentity
from ingot.ore_definitions.simulation_artifacts import (
    read_ore_aggregation_scenario_data,
    read_ore_npv_cube,
)


def _write_gzip(path: Path, lines: list[str]) -> None:
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))


def _write_plain(path: Path, lines: list[str]) -> None:
    path.write_bytes(("\n".join(lines) + "\n").encode())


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
        "# storeFlows : false",
        "# storeCrSt  : 0",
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


@pytest.mark.parametrize("wire_format", ("gzip", "native-text"))
def test_reads_sparse_float_npv_cube_and_preserves_zero_cells(tmp_path, wire_format):
    path = tmp_path / "cube.csv.gz"
    (_write_gzip if wire_format == "gzip" else _write_plain)(path, _npv_lines())

    cube = read_ore_npv_cube(path)

    assert cube.asof.isoformat() == "2025-01-02"
    assert [value.isoformat() for value in cube.dates] == ["2025-07-02"]
    assert cube.ids == ("TradeA",)
    assert cube.samples == 2 and cube.depth == 1
    assert cube.uses_double_precision is False
    assert cube.store_flows is False
    assert cube.store_credit_state_npvs == 0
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


@pytest.mark.parametrize("wire_format", ("gzip", "native-text"))
def test_reads_dense_aggregation_data_and_rejects_missing_or_duplicate_rows(tmp_path, wire_format):
    path = tmp_path / "scenariodata.csv.gz"
    write = _write_gzip if wire_format == "gzip" else _write_plain
    write(path, _scenario_lines())

    data = read_ore_aggregation_scenario_data(path)
    assert data.keys == ((0, "EUR-EONIA"), (2, ""))
    assert data.values.tolist() == [[[0.01, 1.0], [0.02, 1.1]]]
    assert data.data_rows == 4

    write(path, _scenario_lines(["1,0,0,0.01", "1,0,1,1.0", "1,1,0,0.02"]))
    with pytest.raises(ValueError, match="every date/sample/key"):
        read_ore_aggregation_scenario_data(path)

    write(path, _scenario_lines([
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

    path.write_bytes(b"not an ORE cube")
    with pytest.raises(ValueError, match="neither gzip nor native ORE text"):
        read_ore_npv_cube(path)

    path.write_bytes(b"# asof       : \xff\n")
    with pytest.raises(ValueError, match="native ORE text is invalid"):
        read_ore_npv_cube(path)


def test_aggregation_reader_rejects_malformed_gzip_and_unrecognized_plain_text(tmp_path):
    path = tmp_path / "scenariodata.csv.gz"
    path.write_bytes(b"\x1f\x8bgarbage")
    with pytest.raises(ValueError, match="gzip payload is invalid"):
        read_ore_aggregation_scenario_data(path)

    path.write_bytes(b"# this is not aggregation scenario data\n")
    with pytest.raises(ValueError, match="neither gzip nor native ORE text"):
        read_ore_aggregation_scenario_data(path)


def test_npv_cube_serializes_once_deflated_marks_and_sparse_zero_future_marks(tmp_path):
    asof = date(2016, 2, 5)
    dates = (asof, *(asof + timedelta(days=183 * i) for i in range(1, 82)))
    paths = tuple(range(1000))
    marks = np.zeros((82, 1000), dtype=float)
    numeraires = np.ones_like(marks)
    marks[0, :] = 100.123456789
    marks[1, 0] = -123456.789
    numeraires[1, 0] = 3.0
    marks[1, 1] = 0.23456789
    numeraires[1, 1] = 2.0
    marks.setflags(write=False)
    numeraires.setflags(write=False)
    report_values = NpvCubeReportValues(
        asof, "Swap_20y", 100.123456789, tuple(dates[1:]), paths,
        marks, numeraires,
        "<Simulation><Parameters/></Simulation>", False, 0)
    tuple_report_values = NpvCubeReportValues(
        asof, "Swap_20y", 100.123456789, tuple(dates[1:]), paths,
        tuple(tuple(float(value) for value in row) for row in marks),
        tuple(tuple(float(value) for value in row) for row in numeraires),
        "<Simulation><Parameters/></Simulation>", False, 0)
    payload = render_npv_cube_report(report_values)
    assert report_values.raw_marks.values is marks
    assert report_values.numeraires.values is numeraires
    assert gzip.decompress(payload) == gzip.decompress(
        render_npv_cube_report(tuple_report_values))
    assert gzip.decompress(payload) == gzip.decompress(render_npv_cube_report(report_values, compression_level=9))
    path = tmp_path / "cube.csv.gz"
    path.write_bytes(payload)
    cube = read_ore_npv_cube(path)

    expected_negative = float(np.float32(marks[1, 0] / numeraires[1, 0]))
    expected_positive = float(np.float32(marks[1, 1] / numeraires[1, 1]))
    assert cube.values[0, 0, 0, 0] == expected_negative
    assert cube.values[0, 0, 1, 0] == expected_positive
    assert expected_negative < 0 < expected_positive
    assert np.all(cube.values[0, -1, :, 0] == 0.0)
    assert cube.data_rows == 3  # t0 plus two nonzero first-date marks only
    assert cube.t0_values[0] == float(format(report_values.npv_t0, ".9g"))
    assert cube.store_flows is False and cube.store_credit_state_npvs == 0


def test_report_matrices_share_readonly_arrays_and_snapshot_writable_inputs():
    source = np.array([[1.0, 2.0], [3.0, 4.0]])
    matrix = ReportMatrix(source)
    assert not np.shares_memory(matrix.values, source)
    source[0, 0] = 99.0
    assert matrix.values[0, 0] == 1.0
    assert matrix.values.flags.writeable is False

    readonly = np.array([[1.0, 2.0], [3.0, 4.0]])
    readonly.setflags(write=False)
    shared = ReportMatrix(readonly)
    future = shared.rows(slice(1, None))
    assert shared.values is readonly
    assert np.shares_memory(future.values, shared.values)
    assert future.values.flags.writeable is False
    with pytest.raises(ValueError, match="two-dimensional and finite"):
        ReportMatrix(np.asarray([[np.inf]]))


def test_array_backed_aggregation_report_matches_nested_tuple_payload():
    day = date(2025, 7, 2)
    paths = (0, 1)
    eonia = np.asarray([[0.01, -0.02]])
    numeraire = np.asarray([[1.0, 1.1]])
    eonia.setflags(write=False)
    numeraire.setflags(write=False)
    array_values = AggregationScenarioReportValues(
        (day,), paths, ((0, "EUR-EONIA"), (2, "")),
        (("EUR-EONIA", eonia), ("", numeraire)))
    tuple_values = AggregationScenarioReportValues(
        (day,), paths, ((0, "EUR-EONIA"), (2, "")),
        (("EUR-EONIA", ((0.01, -0.02),)), ("", ((1.0, 1.1),))))

    assert array_values.values[0][1].values is eonia
    assert gzip.decompress(render_aggregation_scenario_data_report(array_values)) == (
        gzip.decompress(render_aggregation_scenario_data_report(tuple_values)))



def test_aggregation_stream_matches_eager_bytes_on_odd_blocks_and_captures_source():
    dates = tuple(date(2025, 7, 2) + timedelta(days=i) for i in range(3))
    paths = tuple(range(2057, 0, -2))  # non-contiguous, non-sorted source path order
    keys = ((0, "index α"), (1, "index α"), (2, ""))  # shared qualifier, distinct kinds
    rng = np.random.default_rng(25)
    rates = rng.normal(0.01, 0.02, size=(len(dates), len(paths)))
    rates[0, :6] = (-0.0, 0.0, np.nextafter(0., 1.), -np.nextafter(0., 1.),
                   np.finfo(float).max, np.finfo(float).tiny)
    nums = rng.uniform(0.9, 1.5, size=rates.shape)
    source = {"index α": rates, "": nums}
    for matrix in source.values():
        matrix.setflags(write=False)
    report = AggregationScenarioReportValues(dates, paths, keys, tuple(source.items()))
    expected = [f"# dimDates   : {len(dates)}", f"# dimSamples : {len(paths)}",
                f"# keys       : {len(keys)}", *(f"# {k},{q}" for k,q in keys),
                "#date,sample,key,value"]
    for d in range(len(dates)):
        for i, path in enumerate(paths):
            for k, (_, qualifier) in enumerate(keys):
                value = source[qualifier][d, i]
                expected.append(f"{d + 1},{path},{k},{format(value, '.17g')}")
    payload = ("\n".join(expected) + "\n").encode()
    # Keep the old one-shot compression contract even at level 0, where
    # continuous zlib feeds may choose different stored-block boundaries.
    for level in (0, 1, 9):
        assert render_aggregation_scenario_data_report(report, compression_level=level) == (
            gzip.compress(payload, compresslevel=level, mtime=0))
    stream = stream_aggregation_scenario_data_report(report)
    rates.setflags(write=True)
    rates.fill(99.0)
    nums.setflags(write=True)
    nums.fill(4.0)
    assert len(tuple(stream.iter_bytes())) > 2
    expected_gzip = gzip.compress(payload, compresslevel=1, mtime=0)
    assert b"".join(stream.iter_bytes()) == expected_gzip
    assert b"".join(stream.iter_bytes()) == expected_gzip
    rates[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        stream_aggregation_scenario_data_report(report)
    rates[0, 0] = 99.0
    # A caller-owned ndarray can alter its own dtype metadata without changing
    # its shape or buffer length. Do not reinterpret it as a float64 snapshot.
    rates.dtype = np.int64
    with pytest.raises(ValueError, match="dtype or shape changed"):
        stream_aggregation_scenario_data_report(report)
    assert b"".join(stream.iter_bytes()) == expected_gzip

def test_rawcube_and_netcube_match_float_npvcube_units_once_deflated():
    asof = date(2016, 2, 5)
    future = date(2016, 8, 5)
    ids = (0, 1)
    identity = ScenarioIdentity(
        "rawcube-unit-test", "EUR", "EUR", "LGM", asof, "ACT/365F", ids)
    cube = DiscountedMarkCube(
        ("Swap_20y",), (asof, future),
        (((100.0, -1.0), (100.0, 1.0)),),
        "EUR", "ACT/365F", ids, identity)
    marks = np.asarray([
        [100.0, -123456.789],
        [100.0, 12.3456789],
    ])
    numeraires = np.asarray([[1.0, 3.0], [1.0, 2.0]])

    raw_text, net_text = render_minimal_setup_joint_cubes(
        cube, source_npv_marks=marks, source_numeraires=numeraires)
    raw = list(csv.DictReader(StringIO(raw_text)))
    net = list(csv.DictReader(StringIO(net_text)))
    expected_negative = float(np.float32(marks[0, 1] / numeraires[0, 1]))
    expected_positive = float(np.float32(marks[1, 1] / numeraires[1, 1]))

    assert raw[1]["Value"] == f"{expected_negative:.4f}"
    assert raw[2]["Value"] == f"{expected_positive:.4f}"
    assert [row["Value"] for row in net] == [row["Value"] for row in raw]
    # Deflate first, then store float32 as ORE's NPVCalculator + InMemoryCube do.
    assert raw[1]["Value"] == "-41152.2617"


@pytest.mark.parametrize("compress", [False, True])
def test_aggregation_stream_decodes_split_utf8_and_crlf(tmp_path, monkeypatch, compress):
    from ingot.ore_definitions import simulation_artifacts

    monkeypatch.setattr(simulation_artifacts, "_ARTIFACT_CHUNK_BYTES", 1)
    text = "\r\n".join(_scenario_lines()).replace("EUR-EONIA", "EUR-€ONIA")
    # The old reader used Unicode splitlines; preserve accepted separators
    # even when both a UTF-8 character and a CRLF straddle read boundaries.
    text = text.replace("1,0,1,1.0\r\n", "1,0,1,1.0\u2028")
    path = tmp_path / "scenariodata.csv.gz"
    encoded = text.encode("utf-8")
    path.write_bytes(gzip.compress(encoded) if compress else encoded)
    data = read_ore_aggregation_scenario_data(path)
    assert data.keys == ((0, "EUR-€ONIA"), (2, ""))
    assert data.values.tolist() == [[[0.01, 1.0], [0.02, 1.1]]]


def test_aggregation_stream_rejects_each_size_limit(tmp_path, monkeypatch):
    from ingot.ore_definitions import simulation_artifacts

    text = ("\n".join(_scenario_lines()) + "\n").encode()
    path = tmp_path / "scenariodata.csv.gz"
    compressed = gzip.compress(text)
    assert len(compressed) < len(text)
    monkeypatch.setattr(simulation_artifacts, "_MAX_DECOMPRESSED_BYTES", len(text) - 1)
    path.write_bytes(text)
    with pytest.raises(ValueError, match="file exceeds the size limit"):
        read_ore_aggregation_scenario_data(path)
    path.write_bytes(compressed)
    with pytest.raises(ValueError, match="decompressed size limit"):
        read_ore_aggregation_scenario_data(path)


@pytest.mark.parametrize("compress", [False, True])
def test_npv_stream_preserves_unicode_crlf_and_signed_sparse_depths(tmp_path, monkeypatch, compress):
    from ingot.ore_definitions import simulation_artifacts

    # Split every multibyte character and CRLF across decoder chunks, and
    # retain the old splitlines handling (including Unicode separators).
    monkeypatch.setattr(simulation_artifacts, "_ARTIFACT_CHUNK_BYTES", 1)
    lines = _npv_lines(["0,1,0,0,-2.5", "0,1,0,1,3.25", "0,1,0,2,11",
                        "0,1,0,3,-7", "0,1,1,1,-1.5"])
    lines[4] = "# depth      : 4"
    lines[9] = "# Trade€"
    lines[11] = "# storeFlows : true"
    text = "\r\n".join(lines).replace("0,1,0,2,11\r\n", "0,1,0,2,11\u2028")
    path = tmp_path / "cube.csv.gz"
    encoded = text.encode("utf-8")
    path.write_bytes(gzip.compress(encoded) if compress else encoded)
    # Transport must stream, not slurp the compressed/native file.
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("eager wire read"))
    cube = read_ore_npv_cube(path)
    assert cube.ids == ("Trade€",)
    assert cube.scenario_generator_xml == lines[10].removeprefix("# scenGenDta : ")
    assert cube.store_flows is True and cube.depth == 4
    assert cube.t0_values.tolist() == [1.25]
    assert cube.values.tolist() == [[[[-2.5, 3.25, 11., -7.], [0., -1.5, 0., 0.]]]]
    assert cube.data_rows == 6
    assert not cube.values.flags.writeable and not cube.t0_values.flags.writeable


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_npv_stream_keeps_eager_final_line_semantics(tmp_path, compress, ending):
    # The original splitlines -> join -> StringIO accepts a single final blank
    # logical line. Two blanks create an empty CSV row and still fail below.
    path = tmp_path / "cube"
    encoded = ("\n".join(_npv_lines()) + ending).encode("utf-8")
    path.write_bytes(gzip.compress(encoded) if compress else encoded)
    assert read_ore_npv_cube(path).data_rows == 2


@pytest.mark.parametrize("compress", [False, True])
def test_npv_stream_rejects_blank_row_and_reports_csv_row_number(tmp_path, compress):
    path = tmp_path / "cube"
    encoded = ("\n".join(_npv_lines()) + "\n\n\n").encode()
    path.write_bytes(gzip.compress(encoded) if compress else encoded)
    with pytest.raises(ValueError, match="row 3 must have five fields"):
        read_ore_npv_cube(path)


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(("rows", "message"), [
    (["0,1,0,1,2.5"], "row 2 id or depth is out of range"),
    (["0,1,0,-1,2.5"], "row 2 index must be a non-negative integer"),
    (["0,1,0,0,2.5", "0,1,0,0,3.5"], "strictly ordered"),
    (["0,1,1,0,2.5", "0,1,0,0,3.5"], "strictly ordered"),
    (["0,1,0,0,nan"], "row 2 value is nonfinite"),
    (["0,1,0,0,not_a_number"], "row 2 value is invalid"),
])
def test_npv_stream_rejects_malformed_and_unordered_rows(tmp_path, compress, rows, message):
    path = tmp_path / "cube"
    (_write_gzip if compress else _write_plain)(path, _npv_lines(rows))
    with pytest.raises(ValueError, match=message):
        read_ore_npv_cube(path)


def test_npv_stream_rejects_corrupt_gzip_trailer_and_invalid_utf8(tmp_path, monkeypatch):
    from ingot.ore_definitions import simulation_artifacts
    monkeypatch.setattr(simulation_artifacts, "_ARTIFACT_CHUNK_BYTES", 3)
    path = tmp_path / "cube"
    valid = gzip.compress(("\n".join(_npv_lines()) + "\n").encode())
    for payload in (valid[:-2], valid[:-8] + bytes(8), valid + b"garbage"):
        path.write_bytes(payload)
        with pytest.raises(ValueError, match="gzip payload is invalid"):
            read_ore_npv_cube(path)
    invalid_text = ("\n".join(_npv_lines()) + "\n").encode() + b"\xff"
    path.write_bytes(invalid_text)
    with pytest.raises(ValueError, match="native ORE text is invalid"):
        read_ore_npv_cube(path)


def test_npv_stream_rejects_resource_bounds(tmp_path, monkeypatch):
    from ingot.ore_definitions import simulation_artifacts

    text = ("\n".join(_npv_lines()) + "\n").encode()
    path = tmp_path / "cube"
    compressed = gzip.compress(text)
    assert len(compressed) < len(text)
    monkeypatch.setattr(simulation_artifacts, "_MAX_DECOMPRESSED_BYTES", len(text) - 1)
    path.write_bytes(text)
    with pytest.raises(ValueError, match="file exceeds the size limit"):
        read_ore_npv_cube(path)
    path.write_bytes(compressed)
    with pytest.raises(ValueError, match="decompressed size limit"):
        read_ore_npv_cube(path)
    monkeypatch.setattr(simulation_artifacts, "_MAX_DECOMPRESSED_BYTES", len(text))
    assert read_ore_npv_cube(path).data_rows == 2
    monkeypatch.setattr(simulation_artifacts, "_MAX_CELLS", 1)
    with pytest.raises(ValueError, match="dimensions exceed"):
        read_ore_npv_cube(path)


def test_npv_stream_rejects_missing_t0_and_duplicate_metadata(tmp_path):
    path = tmp_path / "cube"
    lines = _npv_lines()
    _write_gzip(path, [line for line in lines if not line.startswith("0,0,0,0,")])
    with pytest.raises(ValueError, match="missing its per-id t0"):
        read_ore_npv_cube(path)
    lines.insert(11, lines[10])
    _write_gzip(path, lines)
    with pytest.raises(ValueError, match="duplicate scenario-generator metadata"):
        read_ore_npv_cube(path)


def test_saved_cube_digest_streams_exact_compressed_input_and_retains_cap(tmp_path, monkeypatch):
    from hashlib import sha256

    from ingot.adapters.report_inputs import exposure_ccs_saved_cli
    from ingot.errors import UnsupportedInputError

    path = tmp_path / "cube"
    payload = bytes(range(256)) * 10000  # more than one hash chunk
    path.write_bytes(payload)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("eager source digest read"))
    monkeypatch.setattr(exposure_ccs_saved_cli, "_SIZE_LIMIT", len(payload))
    assert exposure_ccs_saved_cli._digest(path) == sha256(payload).hexdigest()
    path_alias = tmp_path / "alias"
    path_alias.symlink_to(path)
    with pytest.raises(UnsupportedInputError, match="regular bounded"):
        exposure_ccs_saved_cli._digest(path_alias)
    monkeypatch.setattr(exposure_ccs_saved_cli, "_SIZE_LIMIT", len(payload) - 1)
    with pytest.raises(UnsupportedInputError, match="regular bounded"):
        exposure_ccs_saved_cli._digest(path)


def test_exact_paired_cube_shape_admission_does_not_relax_generic_guard(tmp_path, monkeypatch):
    from ingot.ore_definitions import simulation_artifacts
    path = tmp_path / "cube"
    lines = _npv_lines()
    lines[4] = "# depth      : 2"
    _write_plain(path, lines)
    monkeypatch.setattr(simulation_artifacts, "_MAX_CELLS", 1)
    with pytest.raises(ValueError, match="dimensions exceed"):
        read_ore_npv_cube(path)
    assert read_ore_npv_cube(path, expected_paired_shape=(1, 1, 2, 2)).values.shape == (1, 1, 2, 2)
    with pytest.raises(ValueError, match="bounded paired source shape"):
        read_ore_npv_cube(path, expected_paired_shape=(1, 1, 3, 2))
    lines[3] = "# samples    : 2049"
    _write_plain(path, lines)
    with pytest.raises(ValueError, match="bounded paired source shape"):
        read_ore_npv_cube(path, expected_paired_shape=(1, 1, 2049, 2))


def test_explicit_compact_wire_digest_limit_is_separate_from_generic(tmp_path, monkeypatch):
    from ingot.adapters.report_inputs import exposure_ccs_saved_cli
    from ingot.errors import UnsupportedInputError
    from hashlib import sha256
    path = tmp_path / "plain-native-cube"
    data = b"native text" * 10
    path.write_bytes(data)
    monkeypatch.setattr(exposure_ccs_saved_cli, "_SIZE_LIMIT", len(data) - 1)
    with pytest.raises(UnsupportedInputError, match="regular bounded"):
        exposure_ccs_saved_cli._digest(path)
    assert exposure_ccs_saved_cli._digest(path, size_limit=len(data)) == sha256(data).hexdigest()
    with pytest.raises(UnsupportedInputError, match="regular bounded"):
        exposure_ccs_saved_cli._digest(path, size_limit=len(data) - 1)
