"""CCS market summary fields for the Exposure command-line output."""
from __future__ import annotations

from ingot.adapters.market_inputs.exposure_ccs_calibration_market import (
    ExposureCcsCalibrationMarket,
)


def ccs_calibration_market_summary(
    market: ExposureCcsCalibrationMarket | None,
) -> dict | None:
    if market is None:
        return None
    return {
        "factor_order": market.requests.factor_order,
        "target_count": market.requests.target_count,
        "swaption_surfaces": {key: {
            "curve_id": value.curve_id, "quote_count": len(value.quote_keys),
            "max_abs_quote_residual": value.max_abs_quote_residual,
        } for key, value in market.swaption_surfaces.items()},
        "fx_vol_surfaces": {key: {
            "curve_id": value.curve_id, "quote_count": len(value.quote_keys),
            "max_abs_quote_residual": value.max_abs_quote_residual,
        } for key, value in market.fx_vol_surfaces.items()},
        "fx_spots": {key: value.value for key, value in market.fx_spots.items()},
        "built_curve_references": sorted(market.curve_objects),
        "curve_max_abs_quote_residual": dict(market.curve_max_abs_quote_residual),
        "curve_blockers": dict(market.curve_blockers),
    }
