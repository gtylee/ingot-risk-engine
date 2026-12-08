"""ORE multi-trade cube text serializers."""
from __future__ import annotations

import csv
from io import StringIO
from xml.etree import ElementTree as ET

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments


def _stored_matrix(cube: DiscountedMarkCube) -> np.ndarray:
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("ORE cube publication requires once-deflated cube values")
    if cube.path_ids != tuple(range(len(cube.path_ids))):
        raise ValueError("ORE cube samples must be contiguous zero-based path identities")
    values = np.asarray(cube.values, dtype=float)
    if (not np.array_equal(values, values.astype(np.float32))
            or not np.all(values[:, :, 0] == values[:, :1, 0])):
        raise ValueError("ORE float cube requires stored float32 values and path-independent t0")
    return values


def render_ore_cube_reports(cube: DiscountedMarkCube,
                            assignments: NettingAssignments) -> tuple[str, str]:
    """Render ReportWriter rawcube/netcube, with native float32 net storage."""
    values = _stored_matrix(cube)
    if assignments.trade_ids != cube.trade_ids:
        raise ValueError("cube netting assignments differ from stored trade identities")
    nets = tuple(sorted(set(assignments.netting_sets)))
    net_values = np.stack([
        np.sum(values[[i for i, value in enumerate(assignments.netting_sets) if value == net]],
               axis=0, dtype=float).astype(np.float32)
        for net in nets
    ])

    def render(ids, labels, matrix):
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value"))
        for i, (identifier, label) in enumerate(zip(ids, labels, strict=True)):
            writer.writerow((identifier, label, 0, cube.dates[0].isoformat(), 0, 0,
                             f"{matrix[i, 0, 0]:.4f}"))
        for i, (identifier, label) in enumerate(zip(ids, labels, strict=True)):
            for d, day in enumerate(cube.dates[1:], 1):
                for p in cube.path_ids:
                    writer.writerow((identifier, label, d, day.isoformat(), p + 1, 0,
                                     f"{matrix[i, p, d]:.4f}"))
        return stream.getvalue()

    return (render(cube.trade_ids, assignments.netting_sets, values),
            render(nets, ("",) * len(nets), net_values))


def render_ore_serialized_cube(cube: DiscountedMarkCube, *, scenario_generator_xml: str) -> str:
    """Render ORE cube_io's sparse, depth-one float cube text format.

    This is the uncompressed representation understood by ORE's cube reader;
    a native build may additionally gzip the same text transport.
    """
    values = _stored_matrix(cube)
    if (ET.fromstring(scenario_generator_xml).tag != "Simulation"
            or "\n" in scenario_generator_xml):
        raise ValueError("one source-resolved scenario generator XML line required")
    stream = StringIO(newline="")
    stream.write("\n".join((
        f"# asof       : {cube.dates[0].isoformat()}",
        f"# numIds     : {len(cube.trade_ids)}",
        f"# numDates   : {len(cube.dates) - 1}",
        f"# samples    : {len(cube.path_ids)}",
        "# depth      : 1", "# usesDblPrc : false", "# dates      : ",
        *(f"# {day.isoformat()}" for day in cube.dates[1:]),
        "# ids        : ", *(f"# {trade}" for trade in cube.trade_ids),
        f"# scenGenDta : {scenario_generator_xml}",
        "# storeFlows : false", "# storeCrSt  : 0", "#id,date,sample,depth,value",
    )) + "\n")
    for i in range(len(cube.trade_ids)):
        stream.write(f"{i},0,0,0,{values[i, 0, 0]:.9g}\n")
        for d in range(1, len(cube.dates)):
            for p in cube.path_ids:
                value = values[i, p, d]
                if value != 0.0:
                    stream.write(f"{i},{d},{p},0,{value:.9g}\n")
    return stream.getvalue()



__all__ = ["render_ore_cube_reports", "render_ore_serialized_cube"]
