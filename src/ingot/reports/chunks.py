"""Bounded byte streams for report serialization and staged publication."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import csv
from dataclasses import dataclass, field
import gzip
from io import StringIO
from itertools import islice
import struct
import zlib


@dataclass(frozen=True, slots=True)
class ReportChunks:
    """A repeatable factory over captured, validated report inputs.

    The publisher consumes one iterator, hashes its actual bytes as staged,
    and only commits a receipt after all streams have completed. Factories
    must not reread source files or depend on mutable valuation state.
    """

    factory: Callable[[], Iterator[bytes]] = field(repr=False)

    def __post_init__(self) -> None:
        if not callable(self.factory):
            raise ValueError("report chunk factory must be callable")

    def iter_bytes(self) -> Iterator[bytes]:
        for chunk in self.factory():
            if not isinstance(chunk, bytes):
                raise ValueError("report chunks must be bytes")
            yield chunk


class _IndependentAggregation(ReportChunks):
    """Large immutable aggregation matrix stream, safe for isolated staging."""

    __slots__ = ()


ReportContent = str | bytes | ReportChunks
_ROWS_PER_CHUNK = 2048


def csv_chunks(rows: Iterable[Iterable[object]]) -> Iterator[bytes]:
    """Use the same CSV dialect as eager reports, with bounded row batches."""
    rows = iter(rows)
    while True:
        with StringIO(newline="") as buffer:
            writer = csv.writer(buffer, lineterminator="\n")
            count = 0
            for row in islice(rows, _ROWS_PER_CHUNK):
                writer.writerow(row)
                count += 1
            if not count:
                return
            yield buffer.getvalue().encode("utf-8")


def text_chunks(lines: Iterable[str]) -> Iterator[bytes]:
    """Encode bounded batches of already formatted text, without delimiters."""
    lines = iter(lines)
    while True:
        batch = tuple(islice(lines, _ROWS_PER_CHUNK))
        if not batch:
            return
        yield "".join(batch).encode("utf-8")


def gzip_report(report: ReportChunks, *, compresslevel: int = 1) -> ReportChunks:
    """Stream the exact gzip.compress(..., mtime=0) transport on this runtime.

    The zero-mtime header is obtained from the runtime itself because the OS
    byte differs across supported Python versions. Compress continuously;
    intermediate flushes would alter both bytes and compression efficiency.
    """
    header = gzip.compress(b"", compresslevel=compresslevel, mtime=0)[:10]

    def chunks() -> Iterator[bytes]:
        yield header
        compressor = zlib.compressobj(compresslevel, zlib.DEFLATED, -zlib.MAX_WBITS)
        checksum = size = 0
        for block in report.iter_bytes():
            checksum = zlib.crc32(block, checksum)
            size += len(block)
            compressed = compressor.compress(block)
            if compressed:
                yield compressed
        yield compressor.flush()
        yield struct.pack("<II", checksum, size & 0xffffffff)

    return ReportChunks(chunks)
