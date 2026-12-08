"""Full original source dispatch, kept independently of fast unit route checks."""
import os

import pytest

from ingot.engine import EngineCapabilityStatus, dispatch_ore_capability
from tests.fixtures.original_dispatch_inventory import (ORE_ROOT, ORIGINAL_ENTRYPOINTS, ORIGINAL_REPORT_CAPABILITIES)


@pytest.mark.skipif(os.environ.get("INGOT_ORIGINAL_CLI_SOURCE") != "1",
    reason="full original raw engine dispatch is an opt-in integration gate")
@pytest.mark.parametrize("relative", ORIGINAL_ENTRYPOINTS)
def test_original_eleven_entrypoints_dispatch_source_bounded_capabilities(relative):
    entrypoint = ORE_ROOT / relative
    assert entrypoint.is_file(), f"missing original ORE entrypoint {relative}"
    decision = dispatch_ore_capability(
        entrypoint, working_directory=entrypoint.parent.parent)
    if relative == "Examples/MinimalSetup/Input/ore.xml":
        assert decision.status is EngineCapabilityStatus.RESOLVED
        assert decision.request is not None
    elif relative == "Examples/CurveBuilding/Input/ore_discountratio_eur.xml":
        assert decision.status is EngineCapabilityStatus.RESOLVED
        assert decision.capability == "curvebuilding_discount_ratio"
        assert decision.prepared_result is not None
    elif relative in ORIGINAL_REPORT_CAPABILITIES:
        assert decision.status is EngineCapabilityStatus.RESOLVED, relative
        assert decision.capability == "original_cli_reports"
        assert decision.prepared_result.capability == ORIGINAL_REPORT_CAPABILITIES[relative]
    else:
        assert decision.status is EngineCapabilityStatus.NOT_APPLICABLE, relative
        assert decision.request is None
