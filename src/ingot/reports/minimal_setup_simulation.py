"""Generic ORE serializers for Monte Carlo cube report values."""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from datetime import date
import math
from typing import TypeAlias

import numpy as np

from ingot.reports.chunks import ReportChunks, _IndependentAggregation, gzip_report
from ingot.reports.formatting import block_writer


@dataclass(frozen=True, slots=True)
class ReportMatrix:
    """Validated read-only float matrix shared by ORE report serializers."""

    values: np.ndarray

    def __post_init__(self) -> None:
        source = self.values
        base_flags = getattr(getattr(source, "base", None), "flags", None)
        if (isinstance(source, np.ndarray) and source.dtype == np.dtype(np.float64)
                and not source.flags.writeable
                and not getattr(base_flags, "writeable", False)):
            matrix = source
        else:
            try:
                matrix = np.array(source, dtype=np.float64, copy=True)
            except (TypeError, ValueError) as exc:
                raise ValueError("report matrix must contain numeric values") from exc
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("report matrix must be two-dimensional and finite")
        matrix.setflags(write=False)
        object.__setattr__(self, "values", matrix)

    @classmethod
    def _validated_view(cls, values: np.ndarray) -> ReportMatrix:
        if values.ndim != 2 or values.flags.writeable:
            raise ValueError("report matrix view must be two-dimensional and read-only")
        result = object.__new__(cls)
        object.__setattr__(result, "values", values)
        return result

    def rows(self, selection: slice) -> ReportMatrix:
        """Return a read-only row view without recopying or rescanning values."""
        return self._validated_view(self.values[selection, :])


ReportMatrixInput: TypeAlias = ReportMatrix | np.ndarray | tuple[tuple[float, ...], ...]


def _report_matrix(values: ReportMatrixInput) -> ReportMatrix:
    return values if isinstance(values, ReportMatrix) else ReportMatrix(values)


@dataclass(frozen=True, slots=True)
class NpvCubeReportValues:
    asof: date
    trade_id: str
    npv_t0: float
    observation_dates: tuple[date, ...]
    path_ids: tuple[int, ...]
    raw_marks: ReportMatrixInput
    numeraires: ReportMatrixInput
    scenario_generator_xml: str
    store_flows: bool
    store_credit_state_npvs: int

    def __post_init__(self) -> None:
        dates, paths = tuple(self.observation_dates), tuple(self.path_ids)
        marks, numeraires = _report_matrix(self.raw_marks), _report_matrix(self.numeraires)
        expected_shape = (len(dates) + 1, len(paths))
        if (not isinstance(self.asof, date) or not self.trade_id or not dates or not paths
                or any(not isinstance(day, date) or day <= self.asof for day in dates)
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or len(set(paths)) != len(paths)
                or any(isinstance(path, bool) or not isinstance(path, int) or path < 0 for path in paths)
                or marks.values.shape != expected_shape
                or numeraires.values.shape != expected_shape
                or np.any(numeraires.values <= 0)
                or not math.isfinite(self.npv_t0) or not self.scenario_generator_xml
                or type(self.store_flows) is not bool
                or isinstance(self.store_credit_state_npvs, bool)
                or not isinstance(self.store_credit_state_npvs, int)
                or self.store_credit_state_npvs < 0):
            raise ValueError("incomplete or invalid NPV cube report values")
        object.__setattr__(self, "observation_dates", dates)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "raw_marks", marks)
        object.__setattr__(self, "numeraires", numeraires)


@dataclass(frozen=True, slots=True)
class AggregationScenarioReportValues:
    observation_dates: tuple[date, ...]
    path_ids: tuple[int, ...]
    keys: tuple[tuple[int, str], ...]
    values: tuple[tuple[str, ReportMatrixInput], ...]

    def __post_init__(self) -> None:
        dates, paths, keys, values = (tuple(self.observation_dates), tuple(self.path_ids),
                                      tuple(self.keys), tuple(self.values))
        matrices = tuple((key, _report_matrix(matrix)) for key, matrix in values)
        value_map = dict(matrices)
        expected = {qualifier for _, qualifier in keys}
        if (not dates or not paths or not keys or len(set(keys)) != len(keys)
                or len(value_map) != len(values) or set(value_map) != expected
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or len(set(paths)) != len(paths)
                or any(isinstance(path, bool) or not isinstance(path, int) or path < 0 for path in paths)
                or any(not isinstance(day, date) for day in dates)
                or any(not isinstance(kind, int) or isinstance(kind, bool) or not isinstance(qualifier, str)
                       for kind, qualifier in keys)
                or any(matrix.values.shape != (len(dates), len(paths))
                       for matrix in value_map.values())):
            raise ValueError("incomplete or invalid aggregation scenario report values")
        object.__setattr__(self, "observation_dates", dates)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "values", matrices)


DEFAULT_REPORT_COMPRESSION_LEVEL = 1


def render_npv_cube_report(
    values: NpvCubeReportValues, *, compression_level: int = DEFAULT_REPORT_COMPRESSION_LEVEL
) -> bytes:
    """Serialize generic typed mark and numeraire values as ORE rawcube data."""
    if not isinstance(values, NpvCubeReportValues):
        raise TypeError("typed NPV cube report values are required")
    marks = values.raw_marks.values
    numeraires = values.numeraires.values
    deflated = marks / numeraires
    cube_values = np.asarray(deflated, dtype=np.float32)
    if (not np.isfinite(deflated).all() or not np.isfinite(cube_values).all()
            or deflated[0, 0] != values.npv_t0):
        raise ValueError("deflated cube report values must be finite")
    lines = [
        f"# asof       : {values.asof.isoformat()}",
        "# numIds     : 1",
        f"# numDates   : {len(values.observation_dates)}",
        f"# samples    : {len(values.path_ids)}",
        "# depth      : 1",
        "# usesDblPrc : false",
        "# dates      : ",
        *(f"# {day.isoformat()}" for day in values.observation_dates),
        "# ids        : ",
        f"# {values.trade_id}",
        f"# scenGenDta : {values.scenario_generator_xml}",
        f"# storeFlows : {str(values.store_flows).lower()}",
        f"# storeCrSt  : {values.store_credit_state_npvs}",
        "#id,date,sample,depth,value",
        f"0,0,0,0,{format(float(deflated[0, 0]), '.9g')}",
    ]
    for date_index in range(len(values.observation_dates)):
        for sample_index, path_id in enumerate(values.path_ids):
            value = float(cube_values[date_index + 1, sample_index])
            if value != 0.0:
                lines.append(f"0,{date_index + 1},{path_id},0,{format(value, '.9g')}")
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=compression_level, mtime=0)


def _aggregation_lines(dates, paths, keys, matrices, writer=None):
    yield "\n".join((
        f"# dimDates   : {len(dates)}",
        f"# dimSamples : {len(paths)}",
        f"# keys       : {len(keys)}",
        *(f"# {kind},{qualifier}" for kind, qualifier in keys),
        "#date,sample,key,value",
    )) + "\n"
    # Keep date -> sample -> key order, including aliases of a qualifier.
    # Format one bounded set of numeric fields at a time. Only path/key
    # indices enter the reusable templates, never source labels or values.
    path_block = max(1, 2048 // len(keys))
    samples = tuple(f"{path},".encode("ascii") for path in paths) if writer else ()
    templates = {}
    for d in range(len(dates)):
        prefix = f"{d + 1},"
        for start in range(0, len(paths), path_block):
            stop = min(start + path_block, len(paths))
            rows = np.stack([matrix[d, start:stop] for matrix in matrices], axis=1)
            if writer:
                yield writer.scenario(rows, prefix.encode("ascii"), samples[start:stop])
                continue
            suffixes = templates.get(start)
            if suffixes is None:
                suffixes = tuple(f"{path},{k},%.17g" for path in paths[start:stop]
                                 for k in range(len(keys)))
                if len(templates) < 8:
                    templates[start] = suffixes
            pattern = prefix + ("\n" + prefix).join(suffixes) + "\n"
            yield pattern % tuple(rows.ravel().tolist())


def _aggregation_inputs(values: AggregationScenarioReportValues):
    if not isinstance(values, AggregationScenarioReportValues):
        raise TypeError("typed aggregation scenario report values are required")
    value_map = {key: matrix.values for key, matrix in values.values}
    return values.observation_dates, values.path_ids, values.keys, value_map


def stream_aggregation_scenario_data_report(values: AggregationScenarioReportValues) -> ReportChunks:
    """Capture immutable report matrices and stream native default gzip bytes.

    The stream owns numeric snapshots; rereading it cannot observe caller
    mutation, even if a caller supplied a read-only view of mutable storage.
    Neither uncompressed text nor compressed output is accumulated in memory.
    """
    dates, paths, keys, value_map = _aggregation_inputs(values)
    snapshots = {}
    shape = len(dates), len(paths)
    for qualifier, matrix in value_map.items():
        if matrix.dtype != np.dtype(np.float64) or matrix.shape != shape:
            raise ValueError("aggregation scenario report matrix dtype or shape changed")
        snapshot = np.frombuffer(matrix.tobytes(order="C"), dtype=np.float64).reshape(shape)
        if not np.isfinite(snapshot).all():
            raise ValueError("aggregation scenario report matrix must contain finite values")
        snapshots[qualifier] = snapshot
    matrices = tuple(snapshots[qualifier] for _, qualifier in keys)

    def blocks():
        for block in _aggregation_lines(dates, paths, keys, matrices, block_writer()):
            yield block.encode("utf-8") if isinstance(block, str) else block

    stream = gzip_report(ReportChunks(blocks), compresslevel=DEFAULT_REPORT_COMPRESSION_LEVEL)
    if len(dates) * len(paths) * len(keys) >= 250_000:
        return _IndependentAggregation(stream.factory)
    return stream


def render_aggregation_scenario_data_report(
    values: AggregationScenarioReportValues, *, compression_level: int = DEFAULT_REPORT_COMPRESSION_LEVEL
) -> bytes:
    """Materialize aggregation data in the existing gzip byte API.

    Preserve one-shot gzip semantics at caller-selected compression levels
    (including level zero, where stored-block boundaries can differ from
    continuous chunk compression).
    """
    dates, paths, keys, value_map = _aggregation_inputs(values)
    matrices = tuple(value_map[qualifier] for _, qualifier in keys)
    text = "".join(_aggregation_lines(dates, paths, keys, matrices))
    return gzip.compress(text.encode("utf-8"), compresslevel=compression_level, mtime=0)
