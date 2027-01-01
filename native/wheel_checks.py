"""Run outside the checkout with both wheels installed, including on each CI target."""
from datetime import date
import gzip

import numpy as np
import pytest

import ingot_report_native as native
from ingot.reports.formatting import block_writer
from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, stream_aggregation_scenario_data_report,
)
from ingot.reports.paired_rows import paired_blocks
from ingot.reports.schema import native_fixed_four


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_bits(dtype):
    rng = np.random.default_rng(417)
    x = np.frombuffer(rng.bytes(65536 * np.dtype(dtype).itemsize), dtype=dtype)
    hi, tiny = np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal
    edges = np.array([0., -0., hi, -hi, tiny, -tiny, .03125, -.03125, 258832.53125,
                      -258832.53125, 1e-5, 1e17, 1e-4, 1e16, 1., -1.], dtype=dtype)
    finite = np.concatenate([edges, x[np.isfinite(x)]])
    for start in range(0, len(finite) - 3, 8192):
        a = finite[start:start + 8192]
        a = a[:len(a) // 4 * 4].reshape(-1, 4)
        labels = tuple(f"{2*i + 1},".encode() for i in range(len(a)))
        fmt = native_fixed_four if dtype == np.float32 else lambda v: format(v, ".17g")
        convert = native.signed_cube if dtype == np.float32 else native.scenario
        expected = "".join(f"2,{2*i+1},{j},{fmt(v)}\n" for i, row in enumerate(a)
                           for j, v in enumerate(row.tolist())).encode()
        assert convert(a, b"2,", labels) == expected
        if dtype == np.float32:
            sparse = "".join(f"2,{2*i+1},{j},{v:.9g}\n" for i, row in enumerate(a)
                             for j, v in enumerate(row.tolist()) if v != 0.)
            assert native.sparse_cube(a, b"2,", labels) == sparse.encode()
            net = "".join(f"2,{2*i+1},1,{fmt(v)}\n" for i, v in enumerate(a[:, 0].tolist()))
            suffixes = tuple(label + b"1," for label in labels)
            assert native.net_cube(a[:, :1].copy(), b"2,", suffixes) == net.encode()


@pytest.mark.parametrize("func,dtype", [(native.scenario, np.float64), (native.signed_cube, np.float32)])
def test_reject_invalid_buffers_and_values(func, dtype):
    for value in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="non-finite"):
            func(np.full((1, 4), value, dtype=dtype), b"", (b"",))
    a = np.zeros((2, 4), dtype=dtype)
    for invalid in (a.astype("i4"), a.astype(a.dtype.newbyteorder()), a.ravel(),
                    a[:, ::2], a[:0], a[:1]):
        with pytest.raises((ValueError, BufferError)):
            func(invalid, b"", (b"", b""))
    with pytest.raises(TypeError):
        func(a, b"", (b"", "bad"))
    if dtype == np.float32:
        with pytest.raises(ValueError):
            func(a.copy()[:, :3].copy(), b"", (b"", b""))


def test_streams(monkeypatch):
    keys = ((0, "λ"), (1, "λ"), (2, ""))
    paths = tuple(range(2057, 0, -2))
    a = np.random.default_rng(913).normal(size=(1, len(paths)))
    source = AggregationScenarioReportValues((date(2026, 1, 1),), paths, keys,
                                             (("λ", a), ("", -a)))
    cube = np.array([[[0., -.03125], [0., .03125], [0., -0.]]], dtype="f")
    signed = np.zeros((1, 3, 1, 2), dtype="f")
    signed[..., 1] = -0.
    prefix = '"A,""β\nC","δ,1",'

    def streams(mode):
        monkeypatch.setenv("INGOT_REPORT_FORMATTER", mode)
        assert block_writer() is (None if mode == "python" else native)
        scenario = b"".join(stream_aggregation_scenario_data_report(source).iter_bytes())
        raw = b"".join(paired_blocks((prefix,), ("t0", "t1"), (0, 1, 2), cube, cube,
                                    signed, native_fixed_four, 2))
        return scenario, raw

    expected = streams("python")
    assert b"1,2057,0," in gzip.decompress(expected[0])
    assert prefix.encode() in expected[1] and b"1,0,-0.0313\n" in expected[1]
    assert streams("native") == streams("auto") == expected


@pytest.mark.parametrize("width", [1, 2, 4])
def test_sparse_net_boundaries(width, monkeypatch):
    from ingot.reports.ore_cube import _report_lines, _serialized_lines
    from ingot.reports.paired_rows import cube_chunks

    ids, dates, paths = ('A,"β\nC', "z"), ("t0", "t1", "t2"), tuple(range(2051))
    values = np.zeros((2, len(paths), 3), dtype="f")
    values[0, :, 0] = -0.
    values[1, -4:, 2] = [.03125, -.03125, -0., 1e-15]
    closeout = -values if width > 1 else None
    flows = np.stack((abs(values), -abs(values)), axis=-1) if width == 4 else None

    def output(mode):
        monkeypatch.setenv("INGOT_REPORT_FORMATTER", mode)
        sparse = cube_chunks("sparse_cube", _serialized_lines, ids, dates, paths, values,
                             "<Simulation/>", closeout, paired_flows=flows)
        net = cube_chunks("net_cube", _report_lines, ids, ("", ""), values, dates, paths,
                          future_depth_by_id={"z": 1}, format_mark=native_fixed_four)
        return b"".join(sparse), b"".join(net)

    sparse, net = output("python")
    assert b"0,0,0,0,-0\n" in sparse and b"1,2,2049," not in sparse
    assert b"1,2,2048,0,-0.03125\n" in sparse and b"2049,1,-0.0313\n" in net
    assert output("native") == (sparse, net)


@pytest.mark.parametrize("convert,width", [(native.net_cube, 1), (native.sparse_cube, 2)])
def test_extra_blocks_require_finite_float32(convert, width):
    for invalid in (np.nan, -np.inf, np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            convert(np.full((1, width), invalid, dtype="f"), b"", (b"",))
    for invalid in (np.zeros((1, 3), dtype="f"), np.zeros((1, width), dtype="d")):
        with pytest.raises(ValueError):
            convert(invalid, b"", (b"",))
