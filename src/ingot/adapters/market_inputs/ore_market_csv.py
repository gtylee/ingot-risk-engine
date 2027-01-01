"""Market quote tokenization and duplicate policy matching ORE CSVLoader."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
import re


@dataclass(frozen=True, slots=True)
class OREQuoteDuplicate:
    source: str
    quote_id: str
    quote_date: date
    kept_line: int
    skipped_line: int
    kept_value: float
    skipped_value: float


def _tokens(line: str, *, keep_edge_fields: bool = False) -> tuple[str, ...]:
    # boost::split(..., is_any_of(",;\t "), token_compress_on) keeps the
    # empty field at either edge; the selected pricing reader does not.
    fields = tuple(re.split(r"[,;\t ]+", line.strip()))
    return fields if keep_edge_fields else tuple(value for value in fields if value)


def _date(value: str) -> date:
    compact = value.strip().replace("-", "")
    if len(compact) != 8 or not compact.isdigit():
        raise ValueError(f"unsupported ORE market date {value!r}")
    return date(int(compact[:4]), int(compact[4:6]), int(compact[6:8]))


_QuoteRecord = tuple[int, date, str, float]


def _ore_quote_records(path: Path, text: str) -> Iterator[_QuoteRecord]:
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = _tokens(line)
        if len(fields) != 3:
            raise ValueError(f"ORE CSVLoader expects 3 fields at {path}:{line_number}")
        try:
            quote_date = _date(fields[0])
            value = float(fields[2])
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"invalid ORE market quote at {path}:{line_number}") from exc
        yield line_number, quote_date, fields[1], value


_bound_records = ContextVar("ore_quote_records", default=None)


@contextmanager
def reuse_quote_records():
    """Share the two distinct CSV grammars only within one market build."""
    @lru_cache(maxsize=2)
    def records(parser, path, text):
        return tuple(parser(path, text))

    token = _bound_records.set(records)
    try:
        yield
    finally:
        _bound_records.reset(token)
        records.cache_clear()


def _helper_fields(path, text):
    for line in text.splitlines():
        yield _tokens(line.partition("#")[0])


def _records(parser, path: Path, text: str):
    bound = _bound_records.get()
    if bound is not None and len(text) <= 1_048_576:
        return bound(parser, path, text)
    return parser(path, text)


def helper_quote_fields(path: Path, contents: bytes):
    # The helper grammar strips inline comments. Dates and prices on
    # unselected rows must remain unparsed, even in the shared scope.
    return _records(_helper_fields, path, contents.decode("utf-8"))


def read_ore_market_quotes(path: Path, asof: date, selected: set[str], *, require_all: bool = True):
    """Read selected quotes with ORE's separator and first-date/name-wins rule.

    Duplicate diagnostics retain the raw source path, both line numbers and
    both values, so the winning quote is auditable against the hashed input.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError("ORE market quote source is unavailable or not UTF-8") from exc
    # Always reread the file. Date, selection, duplicate and missing-quote
    # policies belong to each caller. Large sources continue to stream.
    records = _records(_ore_quote_records, path, text)
    return _select_ore_quotes(path, records, asof, selected, require_all=require_all)


def _select_ore_quotes(path: Path, records: Iterable[_QuoteRecord], asof: date,
                       selected: set[str], *, require_all: bool):
    result: dict[str, float] = {}
    first_line: dict[str, int] = {}
    duplicates: list[OREQuoteDuplicate] = []
    for line_number, quote_date, quote_id, value in records:
        if quote_date != asof or quote_id not in selected:
            continue
        if quote_id in result:
            duplicates.append(OREQuoteDuplicate(str(path), quote_id, quote_date,
                first_line[quote_id], line_number, result[quote_id], value))
            continue
        result[quote_id] = value
        first_line[quote_id] = line_number
    missing = selected - result.keys()
    if require_all and missing:
        raise ValueError(f"selected ORE market quote is missing: {sorted(missing)[0]}")
    return result, tuple(duplicates)
