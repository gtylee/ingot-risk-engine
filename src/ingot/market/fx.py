"""Spot conversion factors from explicitly selected market quotes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Mapping


def fx_spot_conversion_factor(
    fx_spots_asof: Mapping[tuple[str, str], float],
    local_currency: str,
    base_currency: str,
) -> float:
    """Convert one unit of ``local_currency`` to ``base_currency`` at the spot.

    Market quotes use CCY2 per CCY1. The function uses only the explicitly
    selected direct or inverse pair and never builds a cross through another
    currency.
    """
    local = local_currency.upper() if isinstance(local_currency, str) else ""
    base = base_currency.upper() if isinstance(base_currency, str) else ""
    if (len(local) != 3 or not local.isalpha()
            or len(base) != 3 or not base.isalpha()):
        raise ValueError("FX conversion requires three-letter currency codes")
    if local == base:
        return 1.0

    base_per_local_quote = fx_spots_asof.get((base, local))
    local_per_base_quote = fx_spots_asof.get((local, base))
    if base_per_local_quote is None and local_per_base_quote is None:
        raise ValueError(f"no direct or inverse FX spot from {local} to base {base}")

    def quote(value: object, pair: tuple[str, str]) -> float:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(float(value)) or float(value) <= 0):
            raise ValueError(f"FX spot {pair[0]}/{pair[1]} must be positive and finite")
        return float(value)

    direct_factor = (1.0 / quote(base_per_local_quote, (base, local))
                     if base_per_local_quote is not None else None)
    inverse_factor = (quote(local_per_base_quote, (local, base))
                      if local_per_base_quote is not None else None)
    if (direct_factor is not None and inverse_factor is not None
            and not isclose(direct_factor, inverse_factor, rel_tol=1e-12, abs_tol=1e-14)):
        raise ValueError(f"direct and inverse FX spots disagree for {local}/{base}")
    if direct_factor is not None:
        return direct_factor
    assert inverse_factor is not None
    return inverse_factor


@dataclass(frozen=True, slots=True)
class FxSpotPath:
    factor: float
    source_pairs: tuple[tuple[str, str], ...]


def resolve_fx_spot_conversion_path(
    fx_spots_asof: Mapping[tuple[str, str], float],
    local_currency: str,
    base_currency: str,
) -> FxSpotPath:
    """Resolve the shortest configured spot path and its actual source pairs.

    Each pair is quoted as units of CCY2 per unit of CCY1. Longer paths are
    ignored when a shorter configured route exists. All equally short routes
    must agree, and their quote dependencies are retained in the provenance.
    """
    local = local_currency.upper() if isinstance(local_currency, str) else ""
    base = base_currency.upper() if isinstance(base_currency, str) else ""
    if (len(local) != 3 or not local.isascii() or not local.isalpha()
            or len(base) != 3 or not base.isascii() or not base.isalpha()):
        raise ValueError("FX conversion requires three-letter currency codes")
    if local == base:
        return FxSpotPath(1.0, ())

    graph: dict[str, list[tuple[str, float, tuple[str, str]]]] = {}
    for pair, raw_value in fx_spots_asof.items():
        if (not isinstance(pair, tuple) or len(pair) != 2
                or any(not isinstance(ccy, str) or len(ccy) != 3
                       or not ccy.isascii() or not ccy.isalpha() for ccy in pair)):
            raise ValueError(f"invalid selected FX pair {pair!r}")
        left, right = (ccy.upper() for ccy in pair)
        value = raw_value
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(float(value)) or float(value) <= 0):
            raise ValueError(f"FX spot {left}/{right} must be positive and finite")
        spot = float(value)
        source_pair = (left, right)
        graph.setdefault(left, []).append((right, spot, source_pair))
        graph.setdefault(right, []).append((left, 1.0 / spot, source_pair))

    # Carry the conversion factor and visited nodes so every shortest simple
    # route can be compared without allowing cycles to inflate alternatives.
    queue = [(local, 1.0, frozenset((local,)), ())]
    best_depth = {local: 0}
    shortest: int | None = None
    factors: list[float] = []
    sources: set[tuple[str, str]] = set()
    while queue:
        node, factor, visited, route = queue.pop(0)
        depth = len(visited) - 1
        if shortest is not None and depth >= shortest:
            continue
        for neighbor, edge_factor, source_pair in sorted(graph.get(node, ())):
            if neighbor in visited:
                continue
            next_depth = depth + 1
            next_factor = factor * edge_factor
            if neighbor == base:
                if shortest is None:
                    shortest = next_depth
                if next_depth == shortest:
                    factors.append(next_factor)
                    sources.update((*route, source_pair))
                continue
            prior_depth = best_depth.get(neighbor)
            if prior_depth is None or next_depth <= prior_depth:
                best_depth[neighbor] = next_depth
                queue.append((neighbor, next_factor, visited | {neighbor}, (*route, source_pair)))

    if not factors:
        raise ValueError(f"no configured FX conversion path from {local} to {base}")
    reference = factors[0]
    if any(not isclose(value, reference, rel_tol=1e-12, abs_tol=1e-14)
           for value in factors[1:]):
        raise ValueError(f"equally short configured FX paths disagree for {local}/{base}")
    return FxSpotPath(reference, tuple(sorted(sources)))


def fx_spot_conversion_path_factor(
    fx_spots_asof: Mapping[tuple[str, str], float],
    local_currency: str,
    base_currency: str,
) -> float:
    """Convert along the shortest path through explicitly selected spot pairs."""
    return resolve_fx_spot_conversion_path(fx_spots_asof, local_currency, base_currency).factor


def physical_fx_forward_notional(bought_currency: str, bought_amount: float,
                                 sold_currency: str, sold_amount: float,
                                 sold_per_bought_forward: float) -> tuple[float, str]:
    """Native deliverable FX report notional, independent of pair spelling.

    The pinned DiscountingFxForwardEngine compares its sold-currency
    amount with the bought-currency amount converted at the fair forward
    rate (currency sold per currency bought). Return the larger economic
    leg in its original currency; the native strict comparison picks the
    bought leg on a tie. The reporting currency affects only the later
    spot conversion of this selected amount, never the leg choice.
    """
    if (bought_currency == sold_currency
            or any(not isfinite(value) or value <= 0 for value in (
                bought_amount, sold_amount, sold_per_bought_forward))):
        raise ValueError("physical FX report notional requires distinct currencies and positive finite inputs")
    converted = bought_amount * sold_per_bought_forward
    if not isfinite(converted):
        raise ValueError("converted FX forward notional is nonfinite")
    return ((sold_amount, sold_currency) if sold_amount > converted
            else (bought_amount, bought_currency))
