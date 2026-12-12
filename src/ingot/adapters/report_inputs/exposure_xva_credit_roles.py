"""Guard sensitivity consumers that still share a single credit context."""
from __future__ import annotations

from typing import Iterable, Literal

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.errors import UnsupportedInputError


def require_shared_sensitivity_credit(
    assembly: ExposureMarketAssembly, obligors: Iterable[str], *,
    analytic: Literal["xvaSensitivity", "cvaSensi"],
) -> None:
    """Reject selected obligors whose market contexts require different curves.

    Classic XVA sensitivity shares its pricing-context base with ordinary
    static XVA, which consumes the simulation market. The nested CVA side
    report additionally needs ORE's default-market hazard mapping. Compare
    resolved references, including section fallbacks, for selected obligors
    only. Different configuration IDs can legitimately select the same curve.
    """
    selectors = {name: assembly.roles[name].selector for name in ("pricing", "simulation")}
    if analytic == "cvaSensi":
        selectors["default"] = resolve_pricing_configuration(
            assembly.source_files["marketConfigFile"], "default")
    for obligor in sorted(set(obligors)):
        references = {}
        for name, selector in selectors.items():
            mapping = selector.objects.get("DefaultCurves")
            references[name] = mapping.values.get(obligor) if mapping is not None else None
        if any(not reference for reference in references.values()) or len(set(references.values())) != 1:
            detail = ", ".join(f"{name}={reference or 'unmapped'}"
                               for name, reference in references.items())
            raise UnsupportedInputError(
                f"{analytic} requires shared credit curve mappings for {obligor}; "
                f"different or missing role references are unsupported ({detail})")
