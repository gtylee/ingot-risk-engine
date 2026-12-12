"""Bounded, ordered raw CSVLoader records independent of economic pricing."""
from __future__ import annotations

from datetime import date
from math import isfinite
import re

from ingot.adapters.market_inputs.ore_loader_quote_keys import canonical_quote_name, quote_selector
from ingot.adapters.market_inputs.ore_market_csv import _date, _tokens
from ingot.adapters.source_binding import BoundSourceFile
from ingot.conventions.ore_fx_dominance import dominant_fx_unit_currency
from ingot.reports.ore_loader_snapshots import LoaderDatum, LoaderDividend


def source_day(raw: str) -> date:
    if re.fullmatch(r"[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2}", raw) is None:
        raise ValueError(f"unrepresented loader calendar date {raw!r}")
    result = _date(raw)
    if not 1901 <= result.year <= 2199:
        raise ValueError("loader date lies outside the supported QuantLib calendar range")
    return result


def _records(sources: tuple[BoundSourceFile, ...], *, dividends: bool = False):
    for source in sources:
        try:
            lines = source.contents.decode("utf-8").splitlines()
        except UnicodeError as exc:
            raise ValueError(f"loader source {source.path.name!r} is not UTF-8") from exc
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = _tokens(line)
            if len(fields) not in ({3, 4, 5} if dividends else {3}):
                raise ValueError(f"unrepresented loader columns in {source.path.name!r}:{number}")
            raw_date, key, raw_value, *detail = fields
            try:
                when = source_day(raw_date)
                value = float(raw_value)
                if (not isfinite(value) or "_" in raw_value or not key.isascii()
                        or not key.isprintable() or '"' in key):
                    raise ValueError("invalid finite number or ASCII loader name")
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid loader row in {source.path.name!r}:{number}") from exc
            yield when, key, value, detail


def read_market_snapshot(
    sources: tuple[BoundSourceFile, ...], *, asof: date, selectors: frozenset[str],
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
    for when, raw_name, value, _ in _records(sources):
        if when != asof:
            continue
        key = canonical_quote_name(raw_name)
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
                values.setdefault(key, value)
        elif matches:
            quote_selector(key)
            values.setdefault(key, value)
    return tuple(LoaderDatum(asof, key, value) for key, value in sorted(values.items()) if selected(key))


def read_fixing_snapshot(
    sources: tuple[BoundSourceFile, ...], *, asof: date, imply_today: bool, cutoff: date | None,
) -> tuple[LoaderDatum, ...]:
    values: dict[tuple[str, date], float] = {}
    for when, key, value, _ in _records(sources):
        if when < asof or (when == asof and not imply_today) or (cutoff is not None and when <= cutoff):
            values.setdefault((key, when), value)
    return tuple(LoaderDatum(when, key, value) for (key, when), value in sorted(values.items()))


def read_dividend_snapshot(
    sources: tuple[BoundSourceFile, ...], *, selected_names: frozenset[str],
) -> tuple[LoaderDividend, ...]:
    values: dict[tuple[str, date], LoaderDividend] = {}
    for ex_date, key, amount, detail in _records(sources, dividends=True):
        pay_date = source_day(detail[0]) if detail else ex_date
        if len(detail) == 2:
            source_day(detail[1])  # Input validity only; not exported or an as-of filter.
        if key in selected_names:
            values.setdefault((key, ex_date), LoaderDividend(ex_date, key, amount, pay_date))
    return tuple(values[key] for key in sorted(values))
