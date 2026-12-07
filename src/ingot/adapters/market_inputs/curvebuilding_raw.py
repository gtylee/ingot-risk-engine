"""Stable public imports for the pinned raw CurveBuilding market builders."""
from __future__ import annotations

import sys

from ingot.adapters.market_inputs.curvebuilding_raw_contracts import (
    CurveBuildingRawCashflowGroup,
    ORE_SOURCE_COMMIT,
    CurveBuildingRawClosure,
    CurveBuildingRawError,
    CurveBuildingRawPillar,
    CurveBuildingRawSources,
)
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup
from ingot.adapters.market_inputs.curvebuilding_raw_worker import _worker, build_curvebuilding_raw_curves

if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    try:
        _worker()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None

__all__ = [
    "CurveBuildingRawError",
    "CurveBuildingRawCashflowGroup",
    "RateHelperCashflowGroup",
    "CurveBuildingRawSources",
    "CurveBuildingRawPillar",
    "CurveBuildingRawClosure",
    "ORE_SOURCE_COMMIT",
    "build_curvebuilding_raw_curves",
]
