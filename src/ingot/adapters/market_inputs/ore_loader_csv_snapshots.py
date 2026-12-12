"""Bounded, ordered raw CSVLoader records independent of economic pricing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isinf
import re
from sys import float_info

from ingot.adapters.market_inputs.ore_loader_quote_keys import canonical_quote_name, quote_selector
from ingot.adapters.market_inputs.ore_market_csv import _date, _tokens
from ingot.adapters.source_binding import BoundSourceFile
from ingot.conventions.ore_fx_dominance import dominant_fx_unit_currency
from ingot.reports.ore_loader_snapshots import LoaderDatum, LoaderDividend


_DECIMAL_PREFIX = re.compile(
    r"[+-]?(?:inf(?:inity)?|nan(?:\([a-z0-9_]*\))?|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?)",
    re.ASCII | re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RawLoaderRow:
    date: date
    name: str
    value: float
    dividend_payment_date: date | None = None


def source_day(raw: str) -> date:
    if re.fullmatch(r"[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2}", raw) is None:
        raise ValueError(f"unrepresented loader calendar date {raw!r}")
    result = _date(raw)
    if not 1901 <= result.year <= 2199:
        raise ValueError("loader date lies outside the supported QuantLib calendar range")
    return result


def _source_real(raw: str) -> float:
    # Native parseReal uses std::stod without requiring that the entire
    # token be consumed. A decimal prefix is a valid structural record.
    # Unsupported hex literals must not be misread as a decimal zero.
    if raw.lstrip("+-").casefold().startswith("0x"):
        raise ValueError("hexadecimal loader real is unrepresented")
    match = _DECIMAL_PREFIX.match(raw)
    if match is None:
        raise ValueError("invalid loader real")
    token = match[0]
    content = token.casefold().lstrip("+-")
    if content.startswith("nan"):
        return float("nan")
    value = float(token)
    if content.startswith("inf"):
        return value
    mantissa = content.split("e", maxsplit=1)[0]
    if isinf(value) or (abs(value) < float_info.min and any(x in "123456789" for x in mantissa)):
        raise ValueError("loader real is out of range or unrepresented")
    return value


def read_raw_loader_rows(
    sources: tuple[BoundSourceFile, ...], *, dividends: bool = False,
) -> tuple[RawLoaderRow, ...]:
    """Parse native structural fields before any eligibility or datum selection."""
    rows = []
    for source in sources:
        try:
            lines = source.contents.decode("utf-8").splitlines()
        except UnicodeError as exc:
            raise ValueError(f"loader source {source.path.name!r} is not UTF-8") from exc
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = _tokens(line, keep_edge_fields=True)
            if len(fields) not in ({3, 4, 5} if dividends else {3}):
                raise ValueError(f"unrepresented loader columns in {source.path.name!r}:{number}")
            raw_date, key, raw_value, *detail = fields
            try:
                when = source_day(raw_date)
                value = _source_real(raw_value)
                payment = None
                if dividends:
                    payment = source_day(detail[0]) if detail and detail[0] else when
                    if len(detail) == 2 and detail[1]:
                        source_day(detail[1])  # Native parses announcement even though it isn't exported.
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid loader row in {source.path.name!r}:{number}: {exc}") from exc
            rows.append(RawLoaderRow(when, key, value, payment))
    return tuple(rows)


def _require_display_name(name: str) -> None:
    if not name or not name.isascii() or not name.isprintable() or '"' in name:
        raise ValueError(f"unrepresented selected loader identifier {name!r}")


def read_market_snapshot(
    records: tuple[RawLoaderRow, ...], *, asof: date, selectors: frozenset[str],
) -> tuple[LoaderDatum, ...]:
    names = frozenset(quote_selector(selector) for selector in selectors)
    wildcard = tuple(re.compile(re.escape(name).replace(r"\*", ".*"))
                     for name in sorted(names) if "*" in name)
    literal = names if not wildcard else frozenset(name for name in names if "*" not in name)
    # Loader resolves oriented FX duplicates before request selection. Process
    # both orientations whenever even one can affect this as-of snapshot.
    def selected(key: str) -> bool:
        return key in literal or any(pattern.fullmatch(key) for pattern in wildcard)

    values: dict[str, float] = {}
    for row in records:
        if row.date != asof:
            continue
        key = canonical_quote_name(row.name)
        matches = selected(key)
        if key.startswith("FX/RATE/"):
            parts = key.split("/")
            if len(parts) != 4:
                if matches:
                    raise ValueError(f"unrepresented selected ORE FX spot {key!r}")
                continue
            _, _, unit, counter = parts
            inverse = f"FX/RATE/{counter}/{unit}"
            if matches or selected(inverse):
                quote_selector(key)
                if inverse in values:
                    if dominant_fx_unit_currency(unit, counter) != unit:
                        continue
                    del values[inverse]
                values.setdefault(key, row.value)
        elif matches:
            quote_selector(key)
            values.setdefault(key, row.value)
    return tuple(LoaderDatum(asof, key, value) for key, value in sorted(values.items()) if selected(key))


def read_fixing_snapshot(
    records: tuple[RawLoaderRow, ...], *, asof: date, imply_today: bool, cutoff: date | None,
) -> tuple[LoaderDatum, ...]:
    values: dict[tuple[str, date], float] = {}
    for row in records:
        when = row.date
        if when < asof or (when == asof and not imply_today) or (cutoff is not None and when <= cutoff):
            _require_display_name(row.name)
            values.setdefault((row.name, when), row.value)
    return tuple(LoaderDatum(when, key, value) for (key, when), value in sorted(values.items()))


def read_dividend_snapshot(
    records: tuple[RawLoaderRow, ...], *, selected_names: frozenset[str],
) -> tuple[LoaderDividend, ...]:
    values: dict[tuple[str, date], LoaderDividend] = {}
    for row in records:
        if row.name in selected_names:
            _require_display_name(row.name)
            if row.dividend_payment_date is None:
                raise ValueError("loader dividend lacks its parsed payment date")
            values.setdefault((row.name, row.date), LoaderDividend(
                row.date, row.name, row.value, row.dividend_payment_date))
    return tuple(values[key] for key in sorted(values))
