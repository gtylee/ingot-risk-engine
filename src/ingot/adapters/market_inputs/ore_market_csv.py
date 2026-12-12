"""Market quote tokenization and duplicate policy matching ORE CSVLoader."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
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


def read_ore_market_quotes(path: Path, asof: date, selected: set[str], *, require_all: bool = True):
    """Read selected quotes with ORE's separator and first-date/name-wins rule.

    Duplicate diagnostics retain the raw source path, both line numbers and
    both values, so the winning quote is auditable against the hashed input.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError("ORE market quote source is unavailable or not UTF-8") from exc
    result: dict[str, float] = {}
    first_line: dict[str, int] = {}
    duplicates: list[OREQuoteDuplicate] = []
    for line_number, raw in enumerate(lines, 1):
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
        if quote_date != asof or fields[1] not in selected:
            continue
        quote_id = fields[1]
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
