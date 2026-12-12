"""Validate source credit mappings needed by sensitivity consumers."""
from __future__ import annotations

from typing import Iterable, Literal

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.errors import UnsupportedInputError


def require_sensitivity_credit_mappings(
    assembly: ExposureMarketAssembly, obligors: Iterable[str], *,
    market_roles: tuple[Literal["pricing", "simulation"], ...],
) -> None:
    """Require the classic XVA sensitivity consumers' mappings, not equality.

    Reuse the selectors already resolved from this source, including their
    per-key TodayMarket fallbacks. Mapping presence does not prove a par
    sensitivity can be built on split roles. Nested cvaSensi resolves its
    own default-market hazard rather than using this guard.
    """
    mappings = {name: assembly.roles[name].selector.objects.get("DefaultCurves")
                for name in market_roles}
    for obligor in sorted(set(obligors)):
        references = {}
        for name, mapping in mappings.items():
            references[name] = mapping.values.get(obligor) if mapping is not None else None
        if any(not reference for reference in references.values()):
            detail = ", ".join(f"{name}={reference or 'unmapped'}"
                               for name, reference in references.items())
            raise UnsupportedInputError(
                f"xvaSensitivity requires resolved credit curve mappings for {obligor}; "
                f"a required role reference is missing ({detail})")
