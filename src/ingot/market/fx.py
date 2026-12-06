"""Spot conversion factors from explicitly selected market quotes."""
from __future__ import annotations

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
