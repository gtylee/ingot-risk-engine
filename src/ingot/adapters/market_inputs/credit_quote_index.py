"""Run-local selected raw credit rows, preserving caller-specific parsing rules."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from typing import Literal

from ingot.errors import UnsupportedInputError

QuoteStyle = Literal["selected", "spread", "direct"]


class CreditQuoteIndex:
    """Index only requested quote keys from one immutable market snapshot.

    Validation is deferred per query so a malformed quote for one selected
    curve does not block another curve. The historical SpreadCDS/direct-hazard
    readers also reject malformed row shapes anywhere in their source; preserve
    their distinct shape, date, comment and error contracts.
    """

    def __init__(self, raw: bytes, required: set[str], asof: date, *, strip_comments=False):
        self.raw = raw
        self.asof = asof
        self.required = frozenset(required)
        self.strip_comments = strip_comments
        self.digest = sha256(raw).hexdigest()
        self._by_key: dict[str, list[tuple[int, list[str]]]] = {}
        self._first_malformed: int | None = None
        self._decode_error = None
        try:
            self._text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            self._decode_error = exc
            self._text = ""
        for index, line in enumerate(self._text.splitlines()):
            parts = (line.partition("#")[0] if strip_comments else line).split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) != 3 and self._first_malformed is None:
                self._first_malformed = index
            if len(parts) >= 2 and parts[1] in self.required:
                self._by_key.setdefault(parts[1], []).append((index, parts))

    @property
    def text(self) -> str:
        if self._decode_error is not None:
            raise ValueError("raw market data is not UTF-8") from self._decode_error
        return self._text

    def read(self, keys, *, style: QuoteStyle = "selected") -> dict[str, float]:
        self.text  # validate the source before any query
        required = set(keys)
        if not required <= self.required or (style == "direct") != self.strip_comments:
            raise ValueError("credit quote query differs from indexed source scope")
        rows = sorted((row for key in required for row in self._by_key.get(key, ())),
                      key=lambda item: item[0])
        strict = style != "selected"
        direct = style == "direct"
        invalid_shape = ("selected raw market rows must contain date, key and value" if direct
                         else "market row must be date key value")
        error_type = UnsupportedInputError if direct else ValueError
        asof = self.asof.strftime("%Y%m%d")
        dates = {asof} if strict else {asof, self.asof.isoformat()}
        values: dict[str, float] = {}
        for index, parts in rows:
            if strict and self._first_malformed is not None and self._first_malformed <= index:
                raise error_type(invalid_shape)
            key = parts[1]
            if len(parts) != 3:
                raise ValueError(f"malformed market quote {key}")
            if parts[0] not in dates:
                continue
            try:
                value = float(parts[2])
            except ValueError as exc:
                if style == "spread":
                    raise
                message = (f"invalid selected hazard market quote {key!r}" if direct
                           else f"invalid market quote {key}")
                raise error_type(message) from exc
            if not isfinite(value):
                message = (f"non-finite selected hazard market quote {key!r}" if direct else
                           "market quotes must be finite" if strict else f"nonfinite market quote {key}")
                raise error_type(message)
            if key in values and values[key] != value:
                message = (f"conflicting duplicate selected hazard market quote {key!r}" if direct
                           else f"conflicting duplicate market quote {key}")
                raise error_type(message)
            values[key] = value
        if strict and self._first_malformed is not None:
            raise error_type(invalid_shape)
        missing = required - values.keys()
        if missing:
            if direct:
                raise error_type(f"selected hazard market quotes are missing: {sorted(missing)}")
            key = next(iter(k for k in keys if k in missing)) if strict else sorted(missing)[0]
            raise ValueError(f"missing market quote {key}")
        return values


def selected_curve_quote_keys(nodes, curve_ids: set[str]) -> set[str]:
    """Collect explicit keys only; material-field validation stays in builders."""
    return {value for node in nodes if (node.findtext("CurveId") or "").strip() in curve_ids
            for field in (*node.findall("./Quotes/Quote"), *node.findall("./RecoveryRate"))
            if (value := (field.text or "").strip())}
