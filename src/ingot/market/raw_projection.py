"""Explicit ORE-format quote bridge to the bounded named IBOR bootstrap."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Sequence
import re

from ingot.market_builders import IborQuote, build_ibor_snapshot, runtime_ibor_curve
from ingot.market_builders.ibor import SUPPORTED
from ingot.market_graph import BuildContext, DependencyNode
from ingot.market_types import BuiltMarket
from ingot.risk_factors import (QuoteKey, RiskFactorDefinition, RiskFactorKey,
                                RiskFactorRegistry)
from .ql_conventions import _pydate


def _validate_quote_economics(quote_id: str, kind: str, tenor: str,
                              currency: str, index_months: int,
                              fixing_days: int) -> None:
    """Keep each declared helper aligned with the ORE quote's economic axis."""
    parts = quote_id.upper().split("/")
    if kind == "deposit":
        expected = ("MM", "RATE", currency, f"{fixing_days}D", f"{index_months}M")
        if tuple(parts) != expected or tenor.upper() != expected[-1]:
            raise ValueError("deposit quote settlement lag or index tenor differs from helper")
    elif kind == "fra":
        if (len(parts) != 5 or tuple(parts[:3]) != ("FRA", "RATE", currency)
                or not all(re.fullmatch(r"[0-9]+M", token) for token in parts[3:])):
            raise ValueError("FRA quote must declare exact start and end months")
        start, end = (int(token[:-1]) for token in parts[3:])
        if start <= 0 or end - start != index_months or tenor.lower() != f"{start}x{end}":
            raise ValueError("FRA quote endpoints differ from helper tenor or named index")
    elif kind == "swap":
        if (len(parts) != 6 or tuple(parts[:3]) != ("IR_SWAP", "RATE", currency)
                or parts[3] != f"{fixing_days}D" or parts[4] != f"{index_months}M"
                or not re.fullmatch(r"[1-9][0-9]*Y", parts[5])
                or tenor.upper() != parts[5]):
            raise ValueError("swap quote maturity, settlement lag or index tenor differs from helper")
    else:
        raise ValueError("unsupported raw IBOR helper kind")


def build_raw_named_index_market(
    market: BuiltMarket, index_name: str, quote_file: str | Path,
    quote_specs: Sequence[tuple[str, str, str]], *,
    projection_curve_id: str, discount_extrapolate: bool = False,
) -> tuple[BuiltMarket, dict]:
    """Attach a separately quoted projection curve with helper residuals.

    Every active quote ID, helper kind and tenor must be declared explicitly.
    The returned market retains the original discount curve and records the
    distinct projection role and raw quote-file digest.
    """
    key = index_name.strip().upper()
    if key not in SUPPORTED or not projection_curve_id.strip():
        raise ValueError("explicit supported index and projection curve ID are required")
    convention = SUPPORTED[key]
    if convention.currency not in market.discount_curves:
        raise ValueError("projection index needs its currency discount curve")
    discount_id = market.provenance.get(f"discount:{convention.currency}", {}).get("curve_id")
    if projection_curve_id == discount_id:
        raise ValueError("projection and discount curve IDs must be distinct")
    path = Path(quote_file)
    if path.is_symlink() or not path.is_file():
        raise ValueError("raw projection quote file must be a regular file")
    data = path.read_bytes()
    raw: dict[str, float] = {}
    for line in data.decode("utf-8").splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) != 3 or fields[0] != market.asof.strftime("%Y%m%d"):
            raise ValueError("projection quote row must have exact as-of, ID and decimal rate")
        quote_id = fields[1]
        if quote_id in raw:
            raise ValueError(f"duplicate projection quote {quote_id}")
        value = float(fields[2])
        if not isfinite(value):
            raise ValueError("projection market rate must be finite")
        raw[quote_id] = value
    specs = tuple(quote_specs)
    if not specs or len({row[0] for row in specs}) != len(specs) or set(raw) != {row[0] for row in specs}:
        raise ValueError("raw projection quote IDs must exactly match declared helper specifications")
    quotes = []
    definitions = []
    for quote_id, kind, tenor in specs:
        _validate_quote_economics(quote_id, kind, tenor, convention.currency,
                                  convention.tenor_months, convention.fixing_days)
        factor = RiskFactorKey("INDEX_CURVE", key,
                               {"instrument": kind, "tenor": tenor, "source": quote_id})
        quotes.append(IborQuote(quote_id, kind, tenor, raw[quote_id], factor))
        definitions.append(RiskFactorDefinition(factor, "market_rate", "decimal",
                                                convention.currency, "interest_rate", QuoteKey(quote_id)))
    registry = RiskFactorRegistry(definitions)
    source = market.discount_curves[convention.currency]
    counter = source.dayCounter().name()
    if counter == "Actual/360":
        counter_name = "A360"
    elif counter == "Actual/365 (Fixed)":
        counter_name = "A365F"
    else:
        raise ValueError("raw projection bootstrap requires ACT/360 or ACT/365F discount clock")
    discount_snapshot = {
        "asof": market.asof, "currency": convention.currency, "day_counter": counter_name,
        "knots": tuple((_pydate(day), float(df)) for day, df in source.nodes()),
    }
    node = DependencyNode("projection", projection_curve_id, "1", "raw-ore-ibor",
                          input_keys=("convention", "quotes", "registry_digest", "discount_extrapolate"))
    context = BuildContext(node, market.asof,
                           {"convention": convention, "quotes": tuple(quotes),
                            "registry_digest": registry.digest,
                            "discount_extrapolate": discount_extrapolate},
                           {"discount": discount_snapshot})
    projection = build_ibor_snapshot(context, registry)
    diagnostics = projection["diagnostics"]
    if not diagnostics or max(abs(row["residual"]) for row in diagnostics) > 1e-10:
        raise ValueError("projection helper repricing residual exceeds 1e-10")
    forwards = dict(market.forwarding_curves)
    forwards[key] = runtime_ibor_curve(projection)
    provenance = {name: dict(info) for name, info in market.provenance.items()}
    provenance[f"forward:{key}"] = {
        "curve_id": projection_curve_id, "quote_ids": tuple(raw),
        "quote_file_sha256": sha256(data).hexdigest(),
        "registry_digest": registry.digest, "discount_curve_id": discount_id,
        "recipe": "separate-deposit-fra-swap-projection",
    }
    return replace(market, forwarding_curves=forwards, provenance=provenance), projection
