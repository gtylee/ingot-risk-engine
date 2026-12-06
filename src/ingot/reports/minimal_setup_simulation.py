"""Generic ORE serializers for Monte Carlo cube report values."""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from datetime import date
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class NpvCubeReportValues:
    asof: date
    trade_id: str
    npv_t0: float
    observation_dates: tuple[date, ...]
    path_ids: tuple[int, ...]
    raw_marks: tuple[tuple[float, ...], ...]
    numeraires: tuple[tuple[float, ...], ...]
    scenario_generator_xml: str
    store_flows: bool
    store_credit_state_npvs: int

    def __post_init__(self) -> None:
        dates, paths = tuple(self.observation_dates), tuple(self.path_ids)
        marks = tuple(tuple(float(value) for value in row) for row in self.raw_marks)
        numeraires = tuple(tuple(float(value) for value in row) for row in self.numeraires)
        if (not isinstance(self.asof, date) or not self.trade_id or not dates or not paths
                or any(not isinstance(day, date) or day <= self.asof for day in dates)
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or len(set(paths)) != len(paths)
                or any(isinstance(path, bool) or not isinstance(path, int) or path < 0 for path in paths)
                or len(marks) != len(dates) + 1 or len(numeraires) != len(marks)
                or any(len(row) != len(paths) for matrix in (marks, numeraires) for row in matrix)
                or any(not math.isfinite(value) for matrix in (marks, numeraires) for row in matrix for value in row)
                or any(value <= 0 for row in numeraires for value in row)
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
    values: tuple[tuple[str, tuple[tuple[float, ...], ...]], ...]

    def __post_init__(self) -> None:
        dates, paths, keys, values = (tuple(self.observation_dates), tuple(self.path_ids),
                                      tuple(self.keys), tuple(self.values))
        value_map = {key: tuple(tuple(float(value) for value in row) for row in matrix)
                     for key, matrix in values}
        expected = {qualifier for _, qualifier in keys}
        if (not dates or not paths or not keys or len(set(keys)) != len(keys)
                or len(value_map) != len(values) or set(value_map) != expected
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or len(set(paths)) != len(paths)
                or any(isinstance(path, bool) or not isinstance(path, int) or path < 0 for path in paths)
                or any(not isinstance(day, date) for day in dates)
                or any(not isinstance(kind, int) or isinstance(kind, bool) or not isinstance(qualifier, str)
                       for kind, qualifier in keys)
                or any(len(matrix) != len(dates) or any(len(row) != len(paths) for row in matrix)
                       or any(not math.isfinite(value) for row in matrix for value in row)
                       for matrix in value_map.values())):
            raise ValueError("incomplete or invalid aggregation scenario report values")
        object.__setattr__(self, "observation_dates", dates)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "values", tuple((key, value_map[key]) for key, _ in values))


DEFAULT_REPORT_COMPRESSION_LEVEL = 1


def render_npv_cube_report(
    values: NpvCubeReportValues, *, compression_level: int = DEFAULT_REPORT_COMPRESSION_LEVEL
) -> bytes:
    """Serialize generic typed mark and numeraire values as ORE rawcube data."""
    if not isinstance(values, NpvCubeReportValues):
        raise TypeError("typed NPV cube report values are required")
    marks = np.asarray(values.raw_marks, dtype=float)
    numeraires = np.asarray(values.numeraires, dtype=float)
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


def render_aggregation_scenario_data_report(
    values: AggregationScenarioReportValues, *, compression_level: int = DEFAULT_REPORT_COMPRESSION_LEVEL
) -> bytes:
    """Serialize generic factor matrices in ORE aggregation-data order."""
    if not isinstance(values, AggregationScenarioReportValues):
        raise TypeError("typed aggregation scenario report values are required")
    value_map = dict(values.values)
    lines = [
        f"# dimDates   : {len(values.observation_dates)}",
        f"# dimSamples : {len(values.path_ids)}",
        f"# keys       : {len(values.keys)}",
        *(f"# {kind},{qualifier}" for kind, qualifier in values.keys),
        "#date,sample,key,value",
    ]
    for date_index in range(len(values.observation_dates)):
        for sample_index, path_id in enumerate(values.path_ids):
            for key_index, (_, qualifier) in enumerate(values.keys):
                value = value_map[qualifier][date_index][sample_index]
                lines.append(f"{date_index + 1},{path_id},{key_index},{format(value, '.17g')}")
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=compression_level, mtime=0)
