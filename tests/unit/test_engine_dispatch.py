from pathlib import Path

from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability


ORE_ROOT = Path("/Users/gordonlee/Documents/Engine")
ORIGINAL_ENTRYPOINTS = (
    "Examples/Legacy/Example_51/Input/ore.xml",
    "Examples/CurveBuilding/Input/ore_discountratio_eur.xml",
    "Examples/MinimalSetup/Input/ore.xml",
    "Examples/Exposure/Input/ore_fx.xml",
    "Examples/Exposure/Input/ore_fra.xml",
    "Examples/Exposure/Input/ore_capfloor.xml",
    "Examples/Exposure/Input/ore_ccs.xml",
    "Examples/Exposure/Input/ore_swaption.xml",
    "Examples/ExposureWithCollateral/Input/ore_mpor.xml",
    "Examples/CurveBuilding/Input/ore_consistency_ois.xml",
    "Examples/MarketRisk/Input/ore_sensi.xml",
)


def test_original_eleven_entrypoints_dispatch_only_minimal_setup_to_bounded_capability():
    for relative in ORIGINAL_ENTRYPOINTS:
        entrypoint = ORE_ROOT / relative
        assert entrypoint.is_file(), f"missing original ORE entrypoint {relative}"
        decision = dispatch_ore_capability(
            entrypoint, working_directory=entrypoint.parent.parent)
        if relative == "Examples/MinimalSetup/Input/ore.xml":
            assert decision.status is EngineCapabilityStatus.RESOLVED
            assert decision.request is not None
        else:
            assert decision.status is EngineCapabilityStatus.NOT_APPLICABLE, relative
            assert decision.request is None
