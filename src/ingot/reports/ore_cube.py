"""ORE multi-trade cube serializers with bounded row streaming."""
from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments
from ingot.reports.chunks import ReportChunks, csv_chunks, text_chunks


def _stored_matrix(cube: DiscountedMarkCube) -> np.ndarray:
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("ORE cube publication requires once-deflated cube values")
    if cube.path_ids != tuple(range(len(cube.path_ids))):
        raise ValueError("ORE cube samples must be contiguous zero-based path identities")
    values = cube.values.array
    # Check one trade at a time rather than copying the complete cube to
    # float32. The immutable values owner remains shared by the report views.
    if any(not np.array_equal(trade, trade.astype(np.float32))
           or not np.all(trade[:, 0] == trade[0, 0]) for trade in values):
        raise ValueError("ORE float cube requires stored float32 values and path-independent t0")
    return values


def _report_rows(ids, labels, matrix, dates, paths):
    yield ("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value")
    for i, (identifier, label) in enumerate(zip(ids, labels, strict=True)):
        yield (identifier, label, 0, dates[0], 0, 0, f"{matrix[i, 0, 0]:.4f}")
    for i, (identifier, label) in enumerate(zip(ids, labels, strict=True)):
        for d, day in enumerate(dates[1:], 1):
            for p in paths:
                yield (identifier, label, d, day, p + 1, 0, f"{matrix[i, p, d]:.4f}")


def stream_ore_cube_reports(cube: DiscountedMarkCube,
                            assignments: NettingAssignments) -> tuple[ReportChunks, ReportChunks]:
    """Capture native rawcube/netcube values and stream the existing CSV rows."""
    values = _stored_matrix(cube)
    if assignments.trade_ids != cube.trade_ids:
        raise ValueError("cube netting assignments differ from stored trade identities")
    nets = tuple(sorted(set(assignments.netting_sets)))
    net_values = np.stack([
        np.sum(values[[i for i, value in enumerate(assignments.netting_sets) if value == net]],
               axis=0, dtype=float).astype(np.float32)
        for net in nets
    ])
    # Preserve the exact native summation/cast boundary, but detach the net
    # matrix to immutable storage before handing its deferred writer over.
    net_values = np.frombuffer(net_values.tobytes(), dtype=np.float32).reshape(net_values.shape)
    ids, labels = cube.trade_ids, assignments.netting_sets
    dates, paths = tuple(day.isoformat() for day in cube.dates), cube.path_ids
    return (
        ReportChunks(lambda: csv_chunks(_report_rows(ids, labels, values, dates, paths))),
        ReportChunks(lambda: csv_chunks(_report_rows(nets, ("",) * len(nets), net_values, dates, paths))),
    )


def render_ore_cube_reports(cube: DiscountedMarkCube,
                            assignments: NettingAssignments) -> tuple[str, str]:
    """Materialize ReportWriter rawcube/netcube for in-memory consumers."""
    raw, net = stream_ore_cube_reports(cube, assignments)
    return b"".join(raw.iter_bytes()).decode("utf-8"), b"".join(net.iter_bytes()).decode("utf-8")


def _serialized_lines(ids, dates, paths, values, scenario_generator_xml):
    yield "\n".join((
        f"# asof       : {dates[0]}",
        f"# numIds     : {len(ids)}",
        f"# numDates   : {len(dates) - 1}",
        f"# samples    : {len(paths)}",
        "# depth      : 1", "# usesDblPrc : false", "# dates      : ",
        *(f"# {day}" for day in dates[1:]),
        "# ids        : ", *(f"# {trade}" for trade in ids),
        f"# scenGenDta : {scenario_generator_xml}",
        "# storeFlows : false", "# storeCrSt  : 0", "#id,date,sample,depth,value",
    )) + "\n"
    for i in range(len(ids)):
        yield f"{i},0,0,0,{values[i, 0, 0]:.9g}\n"
        for d in range(1, len(dates)):
            for p in paths:
                value = values[i, p, d]
                if value != 0.0:
                    yield f"{i},{d},{p},0,{value:.9g}\n"


def stream_ore_serialized_cube(cube: DiscountedMarkCube, *,
                               scenario_generator_xml: str) -> ReportChunks:
    """Capture the native sparse depth-one cube and its source metadata."""
    values = _stored_matrix(cube)
    if (ET.fromstring(scenario_generator_xml).tag != "Simulation"
            or "\n" in scenario_generator_xml):
        raise ValueError("one source-resolved scenario generator XML line required")
    ids, dates, paths = cube.trade_ids, tuple(day.isoformat() for day in cube.dates), cube.path_ids
    return ReportChunks(lambda: text_chunks(_serialized_lines(
        ids, dates, paths, values, scenario_generator_xml)))


def render_ore_serialized_cube(cube: DiscountedMarkCube, *, scenario_generator_xml: str) -> str:
    """Materialize the uncompressed native sparse cube for in-memory readers."""
    report = stream_ore_serialized_cube(cube, scenario_generator_xml=scenario_generator_xml)
    return b"".join(report.iter_bytes()).decode("utf-8")


__all__ = ["render_ore_cube_reports", "render_ore_serialized_cube",
           "stream_ore_cube_reports", "stream_ore_serialized_cube"]
