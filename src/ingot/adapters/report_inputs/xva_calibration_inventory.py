"""Evidence from curves actually bound by a completed Exposure path run."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ingot.scenario_pricing.curve_grid_validation import scenario_curve_fingerprint_key

if TYPE_CHECKING:
    from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
    from ingot.adapters.scenario_inputs.ore_exposure_generated_paths import OreExposureGeneratedPaths


@dataclass(frozen=True, slots=True)
class ScenarioCurveBinding:
    section: str
    key: str
    reference: str
    path_curve_fingerprint: str


@dataclass(frozen=True, slots=True)
class XvaScenarioRootInventory:
    configuration: str
    market_config_sha256: str
    simulation_sha256: str
    roots: tuple[ScenarioCurveBinding, ...]

    def metadata(self) -> dict[str, object]:
        return {
            "consumer": "XVA",
            "scope": "scenario discount and projection bindings only; not first native report producer",
            "configuration": self.configuration,
            "market_config_sha256": self.market_config_sha256,
            "simulation_sha256": self.simulation_sha256,
            "bindings": tuple((r.section, r.key, r.reference, r.path_curve_fingerprint) for r in self.roots),
            "physical_references": tuple(dict.fromkeys(r.reference for r in self.roots)),
        }


def completed_scenario_curve_roots(assembly: ExposureMarketAssembly, generated: OreExposureGeneratedPaths,
                                   *, artifacts: tuple) -> XvaScenarioRootInventory | None:
    """Intersect the path receipt with the exact simulation selector, never the market catalogue."""
    if not any(r.get("name") == "scenario_cube" and r.get("analytic") == "simulation"
               and r.get("status") == "COMPLETE" for r in artifacts):
        return None
    if not any(r.get("analytic") == "xva" and r.get("status") == "COMPLETE" for r in artifacts):
        return None
    hashes = dict(generated.source_sha256)
    if (any(hashes.get("market:" + k) != v for k, v in assembly.source_sha256.items())
            or hashes.get("simulation_xml") != assembly.simulation_source.source_sha256):
        return None
    role = assembly.roles.get("simulation")
    if role is None:
        return None
    selector = role.selector
    if (selector.selected_configuration != selector.requested_configuration or
            dict(generated.market_role_configurations).get("simulation") != selector.selected_configuration):
        return None

    roots = []
    for section, kind, bindings in (
        ("DiscountingCurves", "discount", generated.scenario_discount_references),
        ("IndexForwardingCurves", "projection", generated.forward_references),
    ):
        selected = selector.objects.get(section)
        if selected is None or len(dict(bindings)) != len(bindings):
            return None
        for key, ref in bindings:
            parts = ref.split("/")
            if (len(parts) != 3 or parts[0] != "Yield" or len(parts[1]) != 3 or not parts[2]
                    or selected.values.get(key) != ref):
                return None
            fingerprint = generated.scenarios.curve_fingerprints.get(scenario_curve_fingerprint_key(kind, ref))
            if not fingerprint:
                return None
            roots.append(ScenarioCurveBinding(section, key, ref, fingerprint))
    return (XvaScenarioRootInventory(selector.selected_configuration, assembly.source_sha256["marketConfigFile"],
                                     assembly.simulation_source.source_sha256, tuple(roots)) if roots else None)
