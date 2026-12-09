"""Source resolution of ORE money-market and overnight futures definitions."""
from __future__ import annotations

import re

from ingot.adapters.ore_curve_conventions import _source_convention, _source_optional, _source_required
from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market_types import FutureMarketQuoteSpec, ResolvedFutureConventionSpec


def decode_future_quote_key(key, currency):
    parts = key.split("/")
    if (len(parts) != 6 or parts[0] not in {"MM_FUTURE", "OI_FUTURE"}
            or parts[1] != "PRICE" or parts[2] != currency or not parts[4]):
        raise UnsupportedInputError(f"invalid selected future price quote {key!r}")
    date_match = re.fullmatch(r"(\d{4})-(\d{2})", parts[3])
    if date_match is None:
        raise UnsupportedInputError("future quote expiry must be YYYY-MM")
    year, month = map(int, date_match.groups())
    if not 1901 <= year <= 2199 or not 1 <= month <= 12:
        raise UnsupportedInputError("future quote expiry outside QuantLib date range")
    return FutureMarketQuoteSpec(parts[0] == "OI_FUTURE", year, month, parts[4])


def resolve_future_convention(root, identifier, currency):
    node = _source_convention(root, "Future", identifier)
    name = _source_required(node, "Index", identifier)
    index = resolve_index(name)
    if index.currency != currency:
        raise UnsupportedInputError("future convention index currency differs from curve")
    rule = _source_optional(node, "DateGenerationRule", identifier) or "IMM"
    netting = _source_optional(node, "OvernightIndexFutureNettingType", identifier) or "Compounding"
    if netting not in {"Averaging", "Compounding"}:
        raise UnsupportedInputError("future convention has unsupported overnight netting type")
    rules = {"IMM", "FirstDayOfMonth"} if index.overnight else {"IMM", "SecondThursday"}
    if rule not in rules:
        raise UnsupportedInputError("future convention date rule differs from index instrument type")
    return ResolvedFutureConventionSpec(identifier, index.name, netting, rule,
                                        _source_optional(node, "Calendar", identifier))
