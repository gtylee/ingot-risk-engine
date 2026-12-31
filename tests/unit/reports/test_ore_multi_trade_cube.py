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
from ingot.ore_definitions.simulation_artifacts import (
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



@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_cube_rejects_nonfinite_values_before_publication(value):
    with pytest.raises(ValueError, match="finite"):
        _cube((((20., value, 0.), (20., -5., 0.)),
               ((-10., -3., 0.), (-10., 8., 0.))))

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


@pytest.mark.parametrize(("path_count", "date_count"), [(19, 83), (2051, 4)])
def test_streaming_cube_bytes_match_independent_eager_rows_and_capture_immutable_values(path_count, date_count):
    """Multiple output batches, cancellation, signs, sparse zeros and CSV quoting."""
    from datetime import timedelta
    from ingot.reports.chunks import gzip_report
    from ingot.reports.ore_cube import stream_ore_cube_reports, stream_ore_serialized_cube

    dates = tuple(date(2026, 1, 1) + timedelta(days=i) for i in range(date_count))
    ids = ('quoted,"α"\r\nsecond', "near cancellation", "Ω\r")
    labels = ('N,1"\n', 'N,1"\n', "N2")
    paths = tuple(range(path_count))
    rng = np.random.default_rng(19)
    values = (rng.standard_normal((3, path_count, date_count)) * 1e6).astype(np.float32).astype(float)
    values[0, :, 0] = -0.0
    values[1, :, 0] = 0.0
    values[2, :, 0] = 15.
    values[0, :, 1] = np.float32(1e20)
    values[1, :, 1] = np.float32(-1e20)
    values[0, :, 2] = -0.0
    values[1, :, 2] = 0.0
    values[2, :6, 1] = np.array([np.nextafter(np.float32(0), np.float32(1)),
                                  -0.00005, 0.00005, -0.00015, 0.00015, -0.0], dtype=np.float32)
    expected_values = values.copy()
    identity = ScenarioIdentity("stream", "GBP", "GBP", "LGM", dates[0], "ACT/365F", paths)
    cube = DiscountedMarkCube(ids, dates, values, "GBP", "ACT/365F", paths, identity)
    raws, nets = stream_ore_cube_reports(cube, NettingAssignments(ids, labels))
    sparse = stream_ore_serialized_cube(cube, scenario_generator_xml="<Simulation/>")
    # Caller-owned array cannot alter any captured data.
    values.fill(3.14)

    def eager_csv(names, net_labels, matrix):
        out = StringIO(newline="")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value"))
        for i, (name, group) in enumerate(zip(names, net_labels, strict=True)):
            writer.writerow((name, group, 0, dates[0].isoformat(), 0, 0, f"{matrix[i, 0, 0]:.4f}"))
        for i, (name, group) in enumerate(zip(names, net_labels, strict=True)):
            for d, day in enumerate(dates[1:], 1):
                for p in paths:
                    writer.writerow((name, group, d, day.isoformat(), p + 1, 0, f"{matrix[i,p,d]:.4f}"))
        return out.getvalue().encode()

    net_values = np.stack([np.sum(expected_values[[0,1]], axis=0, dtype=float).astype(np.float32),
                           np.sum(expected_values[[2]], axis=0, dtype=float).astype(np.float32)])
    assert b"".join(raws.iter_bytes()) == eager_csv(ids, labels, expected_values)
    assert b"".join(nets.iter_bytes()) == eager_csv((labels[0], labels[2]), ("", ""), net_values)
    assert len(tuple(raws.iter_bytes())) > 1
    header = "\n".join((
        "# asof       : 2026-01-01", "# numIds     : 3", f"# numDates   : {date_count - 1}",
        f"# samples    : {path_count}", "# depth      : 1", "# usesDblPrc : false",
        "# dates      : ", *(f"# {d.isoformat()}" for d in dates[1:]),
        "# ids        : ", *(f"# {trade}" for trade in ids),
        "# scenGenDta : <Simulation/>", "# storeFlows : false",
        "# storeCrSt  : 0", "#id,date,sample,depth,value",
    )) + "\n"
    rows = []
    for i in range(len(ids)):
        rows.append(f"{i},0,0,0,{expected_values[i,0,0]:.9g}\n")
        for d in range(1,len(dates)):
            for p in paths:
                v = expected_values[i,p,d]
                if v != 0.:
                    rows.append(f"{i},{d},{p},0,{v:.9g}\n")
    expected = (header + "".join(rows)).encode()
    assert b"".join(sparse.iter_bytes()) == expected
    # The explicit native precision owner must preserve every native output
    # byte, including signed zero and near cancellation, without widening.
    from dataclasses import replace
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    compact = replace(cube, values=NativeStoredFloat32Array.from_values(
        expected_values.astype(np.float32), expected_values.shape, name="native marks"))
    compact_raw, compact_net = stream_ore_cube_reports(compact, NettingAssignments(ids, labels))
    assert b"".join(compact_raw.iter_bytes()) == eager_csv(ids, labels, expected_values)
    assert b"".join(compact_net.iter_bytes()) == eager_csv((labels[0], labels[2]), ("", ""), net_values)
    assert b"".join(stream_ore_serialized_cube(compact, scenario_generator_xml="<Simulation/>").iter_bytes()) == expected
    compressed = gzip_report(sparse)
    assert b"".join(compressed.iter_bytes()) == gzip.compress(expected, compresslevel=1, mtime=0)
    assert b"".join(compressed.iter_bytes()) == gzip.compress(expected, compresslevel=1, mtime=0)


@pytest.mark.parametrize("size", [0, 1, 7, 2048, 150000])
def test_streaming_gzip_byte_identity_across_chunk_boundaries(size):
    from ingot.reports.chunks import ReportChunks, gzip_report

    value = np.random.default_rng(21).integers(0, 256, size, dtype=np.uint8).tobytes()
    stream = ReportChunks(lambda: (value[i:i+719] for i in range(0, len(value), 719)))
    output = b"".join(gzip_report(stream).iter_bytes())
    assert output == gzip.compress(value, compresslevel=1, mtime=0)


def test_double_sparse_cube_roundtrip_and_net_report_never_narrow(tmp_path):
    from ingot.reports.ore_cube import stream_ore_cube_reports, stream_ore_serialized_cube

    a, b = 4_920_934.24995113, -4_920_933.99146351
    cube = _cube((((20.000001, a, 0.), (20.000001, -5.001, 0.)),
                  ((-10.00002, b, 0.), (-10.00002, 8.00019, 0.))))
    assignments = NettingAssignments(cube.trade_ids, ("NS", "NS"))
    sparse = stream_ore_serialized_cube(
        cube, scenario_generator_xml="<Simulation/>", double_precision=True)
    path = tmp_path / "cube.csv.gz"
    path.write_bytes(gzip.compress(b"".join(sparse.iter_bytes())))
    decoded = read_ore_npv_cube(path)
    assert decoded.uses_double_precision and decoded.depth == 1
    np.testing.assert_array_equal(decoded.t0_values, cube.values.array[:, 0, 0])
    np.testing.assert_array_equal(decoded.values[..., 0], cube.values.array[:, :, 1:].transpose(0, 2, 1))
    raw, net = stream_ore_cube_reports(cube, assignments, double_precision=True)
    raw_rows, net_rows = (list(csv.DictReader(StringIO(b"".join(item.iter_bytes()).decode())))
                          for item in (raw, net))
    assert raw_rows[2]["Value"] == f"{a:.4f}"
    assert net_rows[1]["Value"] == f"{a+b:.4f}"
    assert net_rows[1]["Value"] != f"{float(np.float32(a)+np.float32(b)):.4f}"
    with pytest.raises(ValueError, match="stored float32"):
        stream_ore_cube_reports(cube, assignments)


def test_native_wire_text_canonicalizes_only_displayed_zero():
    from ingot.reports.ore_cube import stream_ore_cube_reports

    below = np.nextafter(np.float32(0.00005), np.float32(0))
    above = np.nextafter(np.float32(0.00005), np.float32(0.001))
    cube = _cube((((-0.0, -below, -0.03125), (-0.0, -above, 0.03125)),
                  ((-below, -above, 0.0), (-below, -below, 0.0))))
    assignments = NettingAssignments(cube.trade_ids, ("z-net", "a-net"))
    stored = cube.values.array.tobytes()
    packed = render_ore_serialized_cube(cube, scenario_generator_xml="<Simulation/>")

    def read(chunks):
        report = b"".join(chunks.iter_bytes()).decode()
        return list(csv.DictReader(StringIO(report)))

    legacy = tuple(map(read, stream_ore_cube_reports(cube, assignments, native_ties=True)))
    wire = tuple(map(read, stream_ore_cube_reports(
        cube, assignments, native_ties=True, canonical_display_zero=True)))
    assert len(wire[0]) == len(legacy[0]) and len(wire[1]) == len(legacy[1])
    for old, new in zip(legacy, wire, strict=True):
        assert any(row["Value"] == "-0.0000" for row in old)
        assert new == [dict(row, Value=("0.0000" if row["Value"] == "-0.0000"
                                       else row["Value"])) for row in old]
    assert {"0.0000", "-0.0001", "-0.0313", "0.0313"} <= {
        row["Value"] for row in wire[0]}
    assert cube.values.array.tobytes() == stored
    assert render_ore_serialized_cube(cube, scenario_generator_xml="<Simulation/>") == packed
    with pytest.raises(ValueError, match="native fixed binary32"):
        stream_ore_cube_reports(cube, assignments, canonical_display_zero=True)


def test_cube_output_selection_never_sums_unrequested_net(monkeypatch):
    from ingot.reports import ore_cube

    cube = _cube()
    assignments = NettingAssignments(cube.trade_ids, ("N", "N"))
    both_raw, both_net = ore_cube.stream_ore_cube_reports(cube, assignments)
    _, only_net = ore_cube.stream_ore_cube_reports(cube, assignments, raw_requested=False)
    assert b"".join(only_net.iter_bytes()) == b"".join(both_net.iter_bytes())

    def unexpected(*args, **kwargs):
        raise AssertionError("unrequested cube reduction")

    monkeypatch.setattr(ore_cube.np, "sum", unexpected)
    only_raw, net = ore_cube.stream_ore_cube_reports(cube, assignments, net_requested=False)
    assert net is None
    assert b"".join(only_raw.iter_bytes()) == b"".join(both_raw.iter_bytes())
    monkeypatch.setattr(ore_cube, "_stored_matrix", unexpected)
    assert ore_cube.stream_ore_cube_reports(
        cube, assignments, raw_requested=False, net_requested=False) == (None, None)


@pytest.mark.parametrize("native_ties", [False, True])
@pytest.mark.parametrize("path_count", [1, 3])
def test_direct_net_cube_preserves_old_singleton_reduction_and_snapshots(
        native_ties, path_count, monkeypatch):
    from types import SimpleNamespace
    from ingot.reports import ore_cube

    # Cancellation stresses the original trade-axis summation order. Include
    # signed zeros, half ties, overridden active and inactive signed-gap rows,
    # and one ordinary summed default net.
    ids = tuple(f"trade-{i}" for i in range(34))
    labels = ("active",)*32 + ("inactive", "ordinary")
    paths = tuple(range(path_count))
    dates = (date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1))
    identity = ScenarioIdentity("net", "GBP", "GBP", "LGM", dates[0],
                                "ACT/365F", paths)
    values = np.arange(len(ids)*path_count*len(dates), dtype=np.float32).reshape(
        len(ids), path_count, len(dates))
    values[:, :, 0] = np.array([1e20, 1., -1e20, 3.]*8 + [2., 3.],
                               dtype=np.float32)[:, None]
    cube = DiscountedMarkCube(ids, dates, values, "GBP", "ACT/365F", paths, identity)
    assignments = NettingAssignments(ids, labels)
    active = np.resize(np.array([-0.0, .03125, -0.03125, -0.00001]), (2, path_count))
    inactive = np.resize(np.array([100_000_031.25, -30.5, -0.0]), (2, path_count))
    replacements = {"active": active, "inactive": inactive}
    nets = tuple(sorted(set(labels)))
    old_rows = []
    for label in nets:
        row = np.sum(values[[i for i, n in enumerate(labels) if n == label]],
                     axis=0, dtype=float).astype(np.float32)
        if label in replacements:
            row[:, 1:] = replacements[label].T
        old_rows.append(row)
    old_cube = DiscountedMarkCube(nets, dates, np.stack(old_rows), "GBP", "ACT/365F",
                                  paths, identity)
    _, old = ore_cube.stream_ore_cube_reports(
        old_cube, NettingAssignments(nets, nets), native_ties=native_ties,
        raw_requested=False, future_depth_by_id={"active": 1, "inactive": 0, "ordinary": 0})
    expected = b"".join(old.iter_bytes())

    sums = []
    original = ore_cube.np.sum
    def track(array, *args, **kwargs):
        sums.append(array.shape)
        return original(array, *args, **kwargs)
    monkeypatch.setattr(ore_cube.np, "sum", track)
    candidate = ore_cube.stream_ore_net_cube_with_collateral(
        cube, assignments, {"active": SimpleNamespace(stored_exposure=active)},
        inactive_future={"inactive": inactive}, closeout_depth=True, native_ties=native_ties)
    assert sums == [(32, path_count, 2), (1, path_count, 2), (1, path_count, 3)]
    active[:] = -999
    inactive[:] = 999
    assert b"".join(candidate.iter_bytes()) == expected
    assert b"".join(candidate.iter_bytes()) == expected


def test_paired_grouped_row_emission_retains_signed_zero_and_half_ties():
    from ingot.exposure.array_storage import NativeStoredFloat32Array
    from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
    from ingot.reports.ore_cube import stream_ore_paired_raw_cube
    cube = _cube((((-0., -0.03125, 0.), (-0., -0., 0.03125)),
                  ((1., 0., -0.), (1., 0.03125, -0.03125))))
    values = cube.values.array
    raw = NativeRawCloseoutCube(cube.trade_ids, cube.dates,
        NativeStoredFloat32Array.from_values(values.astype(np.float32), values.shape, name="raw"),
        cube.currency, cube.clock_id, cube.path_ids, cube.identity)
    flows = np.zeros((*values.shape[:2], values.shape[2] - 1, 2), dtype=np.float32)
    flows[..., 1] = -0.0
    flows[0, 0, 0] = (0.03125, -0.03125)
    flows.setflags(write=False)
    assignments = NettingAssignments(cube.trade_ids, ("N", "N"))
    report = stream_ore_paired_raw_cube(cube, raw, assignments, native_ties=True, future_cashflow_depths=flows)
    rows = list(csv.DictReader(StringIO(b"".join(report.iter_bytes()).decode())))
    assert rows[0]["Value"] == "-0.0000"
    assert [r["Value"] for r in rows[2:6]] == ["-0.0313", "-0.0313", "0.0313", "-0.0313"]
    assert [r["Value"] for r in rows[6:10]] == ["-0.0000", "-0.0000", "0.0000", "-0.0000"]


def test_paired_all_positive_zero_flow_blocks_skip_formatting_without_changing_bytes(monkeypatch):
    from dataclasses import replace
    from ingot.exposure.kernels import TradeMarkCube
    from ingot.reports import ore_cube

    base = _cube()
    paths = (0, 1, 2)
    identity = replace(base.identity, path_ids=paths)
    marks = np.repeat(base.values.array[:, :1, :], len(paths), axis=1)
    cube = DiscountedMarkCube(base.trade_ids, base.dates, marks, base.currency, base.clock_id, paths, identity)
    closeout = TradeMarkCube(base.trade_ids, base.dates, marks, base.currency, base.clock_id, paths, identity)
    flows = np.zeros((len(base.trade_ids), len(paths), len(base.dates) - 1, 2), dtype=np.float32)
    flows[0, 2, 0, 1] = -0.0
    flows[0, 0, 1, 0] = 0.03125
    flows[0, 1, 1, 1] = np.nextafter(np.float32(0.0), np.float32(-1.0))
    baseline = flows.astype(np.float64)
    for values in (flows, baseline):
        values.setflags(write=False)

    monkeypatch.setattr(ore_cube, "_PATH_ROW_BLOCK", 2)
    format_mark = ore_cube.native_fixed_four
    formatted = []

    def track(value):
        formatted.append(float(value))
        return format_mark(value)

    monkeypatch.setattr(ore_cube, "native_fixed_four", track)
    assignments = NettingAssignments(cube.trade_ids, ("N", "N"))

    def render(depths, native):
        report = ore_cube.stream_ore_paired_raw_cube(
            cube, closeout, assignments, native_ties=native, future_cashflow_depths=depths)
        return b"".join(report.iter_bytes())

    expected = render(baseline, True)
    assert len(formatted) == 50
    formatted.clear()
    assert render(flows, True) == expected
    assert len(formatted) == 32  # One mark per depth except proven positive-zero blocks.
    rows = list(csv.DictReader(StringIO(expected.decode())))
    assert any(r["Depth"] == "2" and r["Value"] == "0.0313" for r in rows)
    assert sum(r["Depth"] == "3" and r["Value"] == "-0.0000" for r in rows) == 2
    assert render(flows, False) == render(baseline, False)
