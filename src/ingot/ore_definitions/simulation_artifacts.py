"""Bounded structural readers for native ORE text cube transport."""
from __future__ import annotations

import codecs
import csv
import gzip
import math
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import date
from itertools import chain, islice
from pathlib import Path
from typing import BinaryIO, Iterator
from xml.etree import ElementTree as ET

import numpy as np


_MAX_CELLS = 5_000_000
_MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
_CUBE_HEADER = "#id,date,sample,depth,value"
_SCENARIO_HEADER = "#date,sample,key,value"


@dataclass(frozen=True, slots=True)
class OreNpvCube:
    asof: date
    dates: tuple[date, ...]
    ids: tuple[str, ...]
    samples: int
    depth: int
    uses_double_precision: bool
    scenario_generator_xml: str | None
    store_flows: bool | None
    store_credit_state_npvs: int | None
    values: np.ndarray  # [id,date,sample,depth], absent native zero rows remain zero
    t0_values: np.ndarray
    data_rows: int


@dataclass(frozen=True, slots=True)
class OreAggregationScenarioData:
    dim_dates: int
    dim_samples: int
    keys: tuple[tuple[int, str], ...]
    values: np.ndarray  # [date,sample,key], date one-based in the file
    data_rows: int


def _metadata(line: str, prefix: str, artifact: str) -> str:
    if not line.startswith(prefix):
        raise ValueError(f"{artifact} metadata line does not start with {prefix!r}")
    return line[len(prefix):]


def _positive_int(value: str, label: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{label} must be a non-negative integer")
    number = int(value)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _index(value: str, label: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{label} must be a non-negative integer")
    return int(value)


def _float32_from_serialized(value: str, parsed: float) -> float | None:
    try:
        stored = struct.unpack("=f", struct.pack("=f", parsed))[0]
        return stored if format(stored, ".9g") == value else None
    except OverflowError:
        return None


def read_ore_npv_cube(path: Path, *, expected_paired_shape: tuple[int, int, int, int] | None = None) -> OreNpvCube:
    """Read ORE's sparse text cube without materializing its wire payload."""
    stream = _stream_artifact_lines(Path(path), "ORE NPVCube", b"# asof       : ")
    try:
        return _read_npv_lines(stream, expected_paired_shape=expected_paired_shape)
    finally:
        stream.close()


def _read_npv_lines(lines: Iterator[str], *, expected_paired_shape=None) -> OreNpvCube:
    artifact = "ORE NPVCube"
    # The predecessor checked a minimum of 13 logical lines before parsing
    # any metadata. Retain that truncation diagnostic with a bounded prefix.
    prefix = tuple(islice(lines, 13))
    if len(prefix) < 13:
        raise ValueError("ORE NPVCube is truncated before its data section")
    lines = chain(prefix, lines)
    asof_raw = _metadata(next(lines), "# asof       : ", artifact)
    num_ids = _positive_int(_metadata(next(lines), "# numIds     : ", artifact), "numIds")
    num_dates = _positive_int(_metadata(next(lines), "# numDates   : ", artifact), "numDates")
    samples = _positive_int(_metadata(next(lines), "# samples    : ", artifact), "samples")
    depth = _positive_int(_metadata(next(lines), "# depth      : ", artifact), "depth")
    precision = _metadata(next(lines), "# usesDblPrc : ", artifact)
    if precision not in {"true", "false"}:
        raise ValueError("ORE NPVCube usesDblPrc must be true or false")
    uses_double = precision == "true"
    # Guard the declared dimensions before walking potentially huge metadata
    # and before allocating arrays. This is the same bounded cell contract.
    cells = num_ids * num_dates * samples * depth
    if expected_paired_shape is not None:
        # This explicitly bound extension is only for native paired float32
        # source cubes. It cannot widen the general structural-reader limit.
        if ((num_ids, num_dates, samples, depth) != expected_paired_shape or uses_double
                or num_ids > 3 or num_dates > 242 or samples > 2048 or depth not in (2, 4)):
            raise ValueError("ORE NPVCube dimensions differ from bounded paired source shape")
    elif cells > _MAX_CELLS:
        raise ValueError("ORE NPVCube dimensions exceed this validator's bounded memory contract")
    if next(lines) != "# dates      : ":
        raise ValueError("ORE NPVCube dates metadata is missing")
    dates_list: list[date] = []
    try:
        asof = date.fromisoformat(asof_raw)
    except ValueError as exc:
        raise ValueError("ORE NPVCube asof or date list is invalid") from exc
    for _ in range(num_dates):
        line = next(lines, None)
        if line is None:
            raise ValueError("ORE NPVCube date metadata is truncated")
        if line.startswith("# "):
            try:
                dates_list.append(date.fromisoformat(line[2:]))
            except ValueError as exc:
                raise ValueError("ORE NPVCube asof or date list is invalid") from exc
    dates = tuple(dates_list)
    if len(dates) != num_dates or dates[0] <= asof or any(
            right <= left for left, right in zip(dates, dates[1:])):
        raise ValueError("ORE NPVCube dates must be unique, ordered, and after asof")
    ids_header = next(lines, None)
    if ids_header is None:
        raise ValueError("ORE NPVCube id metadata is missing")
    if ids_header != "# ids        : ":
        raise ValueError("ORE NPVCube ids metadata is missing")
    ids_list: list[str] = []
    for _ in range(num_ids):
        line = next(lines, None)
        if line is None:
            raise ValueError("ORE NPVCube id metadata is truncated")
        if line.startswith("# "):
            ids_list.append(line[2:])
    ids = tuple(ids_list)
    if (len(ids) != num_ids or any(not value for value in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("ORE NPVCube ids are missing or duplicated")

    scenario_generator_xml: str | None = None
    store_flows: bool | None = None
    store_credit_state_npvs: int | None = None
    for line in lines:
        if line == _CUBE_HEADER:
            break
        if line.startswith("# scenGenDta : "):
            if scenario_generator_xml is not None:
                raise ValueError("ORE NPVCube has duplicate scenario-generator metadata")
            scenario_generator_xml = line[len("# scenGenDta : "):]
            try:
                node = ET.fromstring(scenario_generator_xml)
            except ET.ParseError as exc:
                raise ValueError("ORE NPVCube scenario-generator XML is malformed") from exc
            if node.tag != "Simulation":
                raise ValueError("ORE NPVCube scenario-generator root must be Simulation")
        elif line.startswith("# storeFlows : "):
            if store_flows is not None:
                raise ValueError("ORE NPVCube has duplicate storeFlows metadata")
            raw_value = line[len("# storeFlows : "):]
            if raw_value not in {"true", "false"}:
                raise ValueError("ORE NPVCube storeFlows metadata is invalid")
            store_flows = raw_value == "true"
        elif line.startswith("# storeCrSt  : "):
            if store_credit_state_npvs is not None:
                raise ValueError("ORE NPVCube has duplicate storeCrSt metadata")
            store_credit_state_npvs = _index(
                line[len("# storeCrSt  : "):], "storeCrSt")
        else:
            raise ValueError("ORE NPVCube contains unsupported metadata")
    else:
        raise ValueError("ORE NPVCube data header is missing")

    values = np.zeros((num_ids, num_dates, samples, depth), dtype=np.float64)
    t0_values = np.zeros(num_ids, dtype=np.float64)
    t0_seen = np.zeros(num_ids, dtype=bool)
    previous: tuple[int, int, int, int] | None = None
    rows = 0
    reader = csv.reader(_normalize_csv_lines(lines, ignore_final_empty=True))
    for row_number, row in enumerate(reader, start=1):
        if len(row) != 5:
            raise ValueError(f"ORE NPVCube row {row_number} must have five fields")
        i, d, sample, level = (_index(raw, f"ORE NPVCube row {row_number} index")
                               for raw in row[:4])
        try:
            value = float(row[4])
        except ValueError as exc:
            raise ValueError(f"ORE NPVCube row {row_number} value is invalid") from exc
        if not math.isfinite(value):
            raise ValueError(f"ORE NPVCube row {row_number} value is nonfinite")
        if i >= num_ids or level >= depth:
            raise ValueError(f"ORE NPVCube row {row_number} id or depth is out of range")
        # The source NPVCube keeps t0 in a separate double vector even when
        # future scenario cells use float storage. Its get() values are exact
        # float32s, so expose that stored value rather than the rounded decimal
        # text as a float64 approximation.
        if not uses_double and d > 0:
            stored = _float32_from_serialized(row[4], value)
            if stored is None:
                raise ValueError(f"ORE NPVCube row {row_number} is not a float-backed cube value")
            value = stored
        key = (i, d, sample, level)
        if previous is not None and key <= previous:
            raise ValueError("ORE NPVCube data keys are not strictly ordered")
        previous = key
        if d == 0:
            if sample != 0 or level != 0 or t0_seen[i]:
                raise ValueError("ORE NPVCube t0 row is invalid or duplicated")
            t0_values[i] = value
            t0_seen[i] = True
        else:
            if d > num_dates or sample >= samples or value == 0.0:
                raise ValueError(f"ORE NPVCube row {row_number} date, sample, or sparse value is invalid")
            # Strict increasing data keys already prove that no sparse
            # future coordinate occurs twice; no dense seen mask is needed.
            values[i, d - 1, sample, level] = value
        rows += 1
    if rows < num_ids or not t0_seen.all():
        raise ValueError("ORE NPVCube is missing its per-id t0 rows")
    values.setflags(write=False)
    t0_values.setflags(write=False)
    return OreNpvCube(asof, dates, ids, samples, depth, uses_double,
                      scenario_generator_xml, store_flows, store_credit_state_npvs,
                      values, t0_values, rows)


_TEXT_LINE_ENDS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_ARTIFACT_CHUNK_BYTES = 64 * 1024


def _bounded_splitlines(stream: BinaryIO, artifact: str) -> Iterator[str]:
    """Incremental UTF-8 decoding with the same boundaries as str.splitlines."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    fragments: list[str] = []
    trailing_cr = ""
    received = 0
    while True:
        block = stream.read(min(_ARTIFACT_CHUNK_BYTES, _MAX_DECOMPRESSED_BYTES + 1 - received))
        received += len(block)
        if received > _MAX_DECOMPRESSED_BYTES:
            raise ValueError(f"{artifact} exceeds the decompressed size limit")
        text = trailing_cr + decoder.decode(block, final=not block)
        trailing_cr = ""
        if block and text.endswith("\r"):
            text, trailing_cr = text[:-1], "\r"
        for part in text.splitlines(keepends=True):
            if part[-1] in _TEXT_LINE_ENDS:
                line = part.rstrip(_TEXT_LINE_ENDS)
                if fragments:
                    fragments.append(line)
                    line = "".join(fragments)
                    fragments.clear()
                yield line
            else:
                fragments.append(part)
        if not block:
            if fragments:
                yield "".join(fragments)
            return


def _stream_artifact_lines(path: Path, artifact: str, header: bytes) -> Iterator[str]:
    if path.stat().st_size > _MAX_DECOMPRESSED_BYTES:
        raise ValueError(f"{artifact} file exceeds the size limit")
    with path.open("rb") as raw:
        starts = raw.read(len(header))
        raw.seek(0)
        if starts.startswith(b"\x1f\x8b"):
            try:
                with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
                    yield from _bounded_splitlines(stream, artifact)
            except (OSError, EOFError, UnicodeError, zlib.error) as exc:
                raise ValueError(f"{artifact} gzip payload is invalid") from exc
        else:
            if starts != header:
                raise ValueError(f"{artifact} is neither gzip nor native ORE text")
            try:
                yield from _bounded_splitlines(raw, artifact)
            except UnicodeError as exc:
                raise ValueError(f"{artifact} native ORE text is invalid") from exc


def _normalize_csv_lines(lines: Iterator[str], *, ignore_final_empty: bool = False) -> Iterator[str]:
    """Join logical lines lazily without changing the aggregation reader."""
    previous = next(lines, None)
    for line in lines:
        yield previous + "\n"
        previous = line
    # An empty final splitline contributes no data after joining with
    # newlines. In particular a single trailing blank is not an extra CSV
    # row in the historical StringIO("\n".join(...)) reader.
    if previous is not None and (previous or not ignore_final_empty):
        yield previous


def read_ore_aggregation_scenario_data(path: Path) -> OreAggregationScenarioData:
    """Read ORE aggregation scenario data without materializing transport text."""
    stream = _stream_artifact_lines(path, "ORE aggregation scenario data", b"# dimDates   : ")
    try:
        return _read_aggregation_lines(stream)
    finally:
        stream.close()


def _read_aggregation_lines(lines: Iterator[str]) -> OreAggregationScenarioData:
    artifact = "ORE aggregation scenario data"
    metadata = [next(lines, None) for _ in range(3)]
    if any(line is None for line in metadata):
        raise ValueError("ORE aggregation scenario data is truncated")
    dim_dates = _positive_int(_metadata(metadata[0], "# dimDates   : ", artifact), "dimDates")
    dim_samples = _positive_int(_metadata(metadata[1], "# dimSamples : ", artifact), "dimSamples")
    n_keys = _positive_int(_metadata(metadata[2], "# keys       : ", artifact), "keys")

    cells = dim_dates * dim_samples * n_keys
    if cells > _MAX_CELLS:
        raise ValueError("ORE aggregation dimensions exceed this validator's bounded memory contract")
    keys: list[tuple[int, str]] = []
    for _ in range(n_keys):
        line = next(lines, None)
        if line is None:
            raise ValueError("ORE aggregation scenario key metadata is truncated")
        if not line.startswith("# "):
            raise ValueError("ORE aggregation scenario key metadata is malformed")
        parts = line[2:].split(",", 1)
        if len(parts) != 2:
            raise ValueError("ORE aggregation scenario key must contain type and qualifier")
        kind = _index(parts[0], "aggregation scenario key type")
        if kind > 6:
            raise ValueError("ORE aggregation scenario key type is outside its enum")
        key = (kind, parts[1])
        if keys and key <= keys[-1]:
            raise ValueError("ORE aggregation scenario keys are duplicated or unordered")
        keys.append(key)
    if next(lines, None) != _SCENARIO_HEADER:
        raise ValueError("ORE aggregation scenario data header is missing")

    values = np.empty((dim_dates, dim_samples, n_keys), dtype=np.float64)
    previous: tuple[int, int, int] | None = None
    rows = 0
    reader = csv.reader(_normalize_csv_lines(lines))
    for row_number, row in enumerate(reader, start=1):
        if len(row) != 4:
            raise ValueError(f"ORE aggregation scenario row {row_number} must have four fields")
        day_index, sample_index, key_index = (
            _index(raw, f"ORE aggregation scenario row {row_number} index")
            for raw in row[:3])
        try:
            value = float(row[3])
        except ValueError as exc:
            raise ValueError(f"ORE aggregation scenario row {row_number} value is invalid") from exc
        if not math.isfinite(value):
            raise ValueError(f"ORE aggregation scenario row {row_number} value is nonfinite")
        if (day_index < 1 or day_index > dim_dates or sample_index >= dim_samples
                or key_index >= n_keys):
            raise ValueError(f"ORE aggregation scenario row {row_number} index is out of range")
        key = (day_index, sample_index, key_index)
        if previous is not None and key <= previous:
            raise ValueError("ORE aggregation scenario data keys are not strictly ordered")
        previous = key
        values[day_index - 1, sample_index, key_index] = value
        rows += 1
    # Strictly increasing, in-range coordinates prove every cell is present
    # once at full cardinality, without a parallel boolean tensor.
    if rows != cells:
        raise ValueError("ORE aggregation scenario data must contain every date/sample/key value")
    values.setflags(write=False)
    return OreAggregationScenarioData(dim_dates, dim_samples, tuple(keys), values, rows)
