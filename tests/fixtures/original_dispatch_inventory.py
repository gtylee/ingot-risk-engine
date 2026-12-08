"""Expected capability ownership for original raw ORE source entrypoints."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
import os
from pathlib import Path

ORE_ROOT = Path(os.environ.get("INGOT_ORE_ROOT", NATIVE_ROOT))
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
ORIGINAL_REPORT_CAPABILITIES = {
    "Examples/Exposure/Input/ore_ccs.xml": "exposure_ccs_original",
    "Examples/Exposure/Input/ore_swaption.xml": "exposure_observation_exercise",
    "Examples/Exposure/Input/ore_fx.xml": "exposure_linear_lgm_original",
    "Examples/Exposure/Input/ore_fra.xml": "exposure_linear_lgm_original",
    "Examples/Exposure/Input/ore_capfloor.xml": "exposure_linear_lgm_original",
    "Examples/MarketRisk/Input/ore_sensi.xml": "market_risk_sensitivity",
    "Examples/ExposureWithCollateral/Input/ore_mpor.xml": "exposure_mpor_consumer",
    "Examples/CurveBuilding/Input/ore_consistency_ois.xml": "curvebuilding_scoped_reports",
}
