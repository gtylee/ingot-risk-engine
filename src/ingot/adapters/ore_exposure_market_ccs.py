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
        "selected_helper_currency_fields": [
            {
                "output_reference": item.output_reference,
                "segment_type": item.segment_type,
                "source_file": item.source_file,
                "field_name": item.field_name,
                "token": item.token,
                "source_path": item.source_path,
                "source_sha256": item.source_sha256,
                "quote_ids": item.quote_ids,
                "dependency_reference": item.dependency_reference,
                "token_kind": item.token_kind,
            }
            for item in market.helper_currency_fields
        ],
    }
