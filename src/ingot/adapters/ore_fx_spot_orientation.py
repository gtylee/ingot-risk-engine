"""Resolve a selected FX spot from its oriented raw ORE quote sources."""
from __future__ import annotations

from collections.abc import Mapping

from ingot.errors import UnsupportedInputError


# OREData/ored/utilities/basicparsers.cpp::fxDominance. This ordering is used
# only when inverse FX selection is enabled and both raw quote directions exist.
_ORE_FX_DOMINANCE_ORDER = (
    "XAU", "XAG", "XPT", "XPD", "EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "ZAR",
    "MYR", "SGD", "DKK", "NOK", "SEK", "HKD", "THB", "TWD", "MXN", "CNY", "CNH", "JPY",
    "IDR", "KRW",
)


def ore_dominant_fx_source(first: str, second: str) -> str:
    """Return ORE's dominant raw orientation for a pair of present quotes."""
    positions = {currency: i for i, currency in enumerate(_ORE_FX_DOMINANCE_ORDER)}
    p1, p2 = positions.get(first), positions.get(second)
    if p1 is not None and p2 is not None:
        return first + second if p1 < p2 else second + first
    if p1 is None and p2 is None:
        # ORE preserves the orientation encountered first for unknown pairs.
        # A merged snapshot cannot recover loader order, so this is ambiguous.
        return ""
    if first == "JPY":
        return second + first
    if second == "JPY":
        return first + second
    return first + second if p1 is not None else second + first


def select_fx_spot_source(
    raw_quotes: Mapping[str, float], first: str, second: str, *, allow_inverse: bool,
) -> tuple[str, float]:
    """Select and orient one raw spot quote without changing caller policy."""
    direct_id = f"FX/RATE/{first}/{second}"
    inverse_id = f"FX/RATE/{second}/{first}"
    source_id = direct_id
    if allow_inverse:
        has_direct, has_inverse = direct_id in raw_quotes, inverse_id in raw_quotes
        if has_direct and has_inverse:
            dominant = ore_dominant_fx_source(first, second)
            if not dominant:
                raise UnsupportedInputError(
                    f"conflicting FX spot orientations {direct_id!r} and {inverse_id!r} "
                    "have no ORE dominance rule")
            source_id = f"FX/RATE/{dominant[:3]}/{dominant[3:]}"
        elif not has_direct and has_inverse:
            source_id = inverse_id
    if source_id not in raw_quotes:
        raise ValueError(f"missing raw FX spot quote for {first}{second} ({direct_id})")
    source_value = raw_quotes[source_id]
    if not (0.0 < source_value < float("inf")):
        raise ValueError(f"FX spot {source_id!r} must be positive and finite")
    value = source_value if source_id == direct_id else 1.0 / source_value
    if not (0.0 < value < float("inf")):
        raise ValueError(f"FX spot {source_id!r} has an invalid reciprocal")
    return source_id, value
