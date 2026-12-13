"""Source scope for ordinary FX forwards plus European ATM-vol options."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.cross_asset import OreProcessConfiguration
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly


def ordinary_fx_forward_option_scope(
    assembly: ExposureMarketAssembly, process: OreProcessConfiguration,
) -> bool:
    """Select the verified regular-grid, non-MPOR source configuration.

    Credit/CSA controls and cube precision are handled by the calling XVA
    route. This predicate does not admit any new product or pricing engine.
    """
    if (set(assembly.product_types) != {"FxForward", "FxOption"}
            or assembly.simulation_source.fx_volatility_decay != "ConstantVariance"
            or process.grid_input.kind != "uniform"
            or process.sequence != "SobolBrownianBridge"):
        return False
    active = assembly.report_request.active_by_name
    xva = active.get("xva")
    sim = active.get("simulation")
    off = {"", "n", "no", "false", "0"}
    if (xva is None or sim is None or "xvaSensitivity" in active
            or xva.parameter("calculationType", "Symmetric") != "Symmetric"
            or xva.parameter("mporCashFlowMode", "None") not in {"", "None"}
            or xva.parameter("cvaSensi", "N").casefold() not in off
            or xva.parameter("useDoublePrecisionCubes", "N").casefold() not in off
            or sim.parameter("scenarioFile")
            or any(sim.parameter(name, "N").casefold() not in off for name in (
                "amc", "storeExerciseValues", "storeSensis", "storeSurvivalProbabilities",
                "cubeNpvOverlay", "allowPartialScenarios",
            ))):
        return False
    # The generic process projection preserves Sobol order but carries no
    # paired closeout controls. Exclude even an explicit zero-day lag, which
    # can introduce a second cube depth.
    parameters = ET.parse(assembly.simulation_source.path).getroot().find("Parameters")
    if (parameters is None or parameters.findall("CloseOutLag")
            or parameters.findtext("MporMode", "ActualDate").strip() != "ActualDate"
            or parameters.findtext("TimeStepsPerYear", "0").strip() not in {"", "0"}
            or parameters.findtext("storeFlows", "N").strip().casefold()
            not in off
            or parameters.findtext("storeCreditStateNPVs", "0").strip() not in {"", "0"}):
        return False
    # The FX pricing adapter separately validates the complete engine
    # contract (including product parameter restrictions).
    engines = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
    option = engines.findall("Product[@type='FxOption']")
    if (len(option) != 1
            or option[0].findtext("Model", "").strip() != "GarmanKohlhagen"
            or option[0].findtext("Engine", "").strip() != "AnalyticEuropeanEngine"):
        return False
    measure_vols = assembly.roles["simulation"].selector.objects.get("FxVolatilities")
    if measure_vols is None:
        return False
    selected = (set(measure_vols.values.values())
                & assembly.available_fx_volatilities.keys())
    return bool(selected) and all(
        assembly.available_fx_volatilities[key].dimension == "ATM" for key in selected)
