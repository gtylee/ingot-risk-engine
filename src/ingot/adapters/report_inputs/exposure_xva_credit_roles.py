"""Validate source credit mappings needed by sensitivity consumers."""
from __future__ import annotations

from typing import Iterable, Literal

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.errors import UnsupportedInputError


def require_shared_sensitivity_credit(
    assembly: ExposureMarketAssembly, obligors: Iterable[str], *,
    analytic: Literal["xvaSensitivity", "cvaSensi"],
) -> None:
    """Require each selected sensitivity credit role to map every obligor.

    Classic XVA sensitivity uses simulation-market credit curves for its
    exposure base and factor shocks. Nested CVA sensitivity uses a separate
    default-market hazard mapping. Different references across pricing and
    simulation roles are supported when each required mapping is resolved.
    """
    selectors = {name: assembly.roles[name].selector for name in ("pricing", "simulation")}
    for obligor in sorted(set(obligors)):
        references = {}
        for name, selector in selectors.items():
            mapping = selector.objects.get("DefaultCurves")
            references[name] = mapping.values.get(obligor) if mapping is not None else None
        if any(not reference for reference in references.values()):
            detail = ", ".join(f"{name}={reference or 'unmapped'}"
                               for name, reference in references.items())
            raise UnsupportedInputError(
                f"{analytic} requires resolved credit curve mappings for {obligor}; "
                f"a required role reference is missing ({detail})")
