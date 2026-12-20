"""Source identities for direct curve roots in completed Exposure pricing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly


@dataclass(frozen=True, slots=True)
class PricingCurveRoot:
    section: Literal["DiscountingCurves", "IndexForwardingCurves"]
    key: str
    reference: str


@dataclass(frozen=True, slots=True)
class PricingCurveRootInventory:
    """Direct bound roots only; not a native built-object snapshot."""
    configuration: str
    market_config_sha256: str
    roots: tuple[PricingCurveRoot, ...]

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(root.reference for root in self.roots))

    def metadata(self) -> dict[str, object]:
        return {
            "producer": "PRICING",
            "scope": "direct source-bound discount and index roots; not native built-object coverage",
            "configuration": self.configuration,
            "market_config_sha256": self.market_config_sha256,
            "bindings": tuple((r.section, r.key, r.reference) for r in self.roots),
            "physical_references": self.references,
        }


def completed_pricing_curve_roots(
    assembly: ExposureMarketAssembly, *, artifacts: tuple,
) -> PricingCurveRootInventory | None:
    """Read bound inputs, never touch dormant mappings or build additional curves."""
    if not any(row.get("name") == "npv" and row.get("analytic") == "npv"
               and row.get("status") == "COMPLETE" for row in artifacts):
        return None
    role = assembly.roles.get("pricing")
    if role is None or role.selector.selected_configuration != role.selector.requested_configuration:
        return None
    roots: list[PricingCurveRoot] = []
    for section, bound in (("DiscountingCurves", role.discount_curves),
                           ("IndexForwardingCurves", role.index_curves)):
        selected = role.selector.objects[section].values
        for key, curve in sorted(bound.items()):
            reference = selected.get(key, "")
            identity = reference.split("/")
            if (len(identity) != 3 or identity[0] != "Yield" or len(identity[1]) != 3
                    or not identity[2] or assembly.available_curves.get(reference) is not curve):
                return None
            roots.append(PricingCurveRoot(section, key, reference))
    return (PricingCurveRootInventory(
        role.selector.selected_configuration, assembly.source_sha256["marketConfigFile"], tuple(roots))
        if roots else None)
