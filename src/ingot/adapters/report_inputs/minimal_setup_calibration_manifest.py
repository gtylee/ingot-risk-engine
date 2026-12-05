"""Raw MinimalSetup calibration manifest and source-bound completeness gate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.reports.market_calibration import YieldCalibration
from ingot.reports.market_calibration_full import CalibrationCashflow
from ingot.reports.market_calibration_vols import VolatilityCalibrationObject


@dataclass(frozen=True, slots=True)
class MinimalCalibrationManifest:
    """Source-selected calibration object IDs from one raw TodaysMarket file."""

    yield_curve_ids: tuple[str, ...]
    fx_vol_ids: tuple[str, ...]
    ir_vol_ids: tuple[str, ...]

    @classmethod
    def from_raw_todaysmarket(cls, xml: bytes | str) -> "MinimalCalibrationManifest":
        root = ET.fromstring(xml)
        if root.tag != "TodaysMarket":
            raise ValueError("expected raw TodaysMarket XML")

        def specs(section: str, tag: str) -> tuple[str, ...]:
            node = root.find(f"./{section}[@id='default']")
            if node is None:
                raise ValueError(f"required {section} mapping is missing")
            values = tuple((child.text or "").strip() for child in node)
            if any(child.tag != tag for child in node) or any(not value for value in values):
                raise ValueError(f"invalid {section} market mapping")
            return values

        yield_specs = (specs("DiscountingCurves", "DiscountingCurve")
                       + specs("YieldCurves", "YieldCurve")
                       + specs("IndexForwardingCurves", "Index"))
        fx_specs = specs("FxVolatilities", "FxVolatility")
        ir_specs = specs("SwaptionVolatilities", "SwaptionVolatility")
        if not yield_specs or not fx_specs or not ir_specs:
            raise ValueError("MinimalSetup calibration market object manifest is incomplete")
        curve_ids = tuple(dict.fromkeys(spec.rsplit("/", 1)[-1] for spec in yield_specs))
        return cls(curve_ids,
                   tuple(spec.rsplit("/", 1)[-1] for spec in fx_specs), ir_specs)

    def require_complete(self, *, yield_metadata: Mapping[str, object],
                         fx_vol_metadata: Mapping[str, object],
                         ir_vol_metadata: Mapping[str, object],
                         helper_cashflows: Mapping[str, object]) -> None:
        """Gate source-bound metadata before a report can emit any rows."""
        requested = (
            ("yield curves", set(self.yield_curve_ids), yield_metadata),
            ("FX volatility", set(self.fx_vol_ids), fx_vol_metadata),
            ("IR volatility", set(self.ir_vol_ids), ir_vol_metadata),
            ("helper cashflows", set(self.yield_curve_ids), helper_cashflows),
        )
        for label, expected, supplied in requested:
            if set(supplied) != expected or any(value is None for value in supplied.values()):
                raise ValueError(f"complete computed {label} calibration metadata is required")
        if any(not isinstance(value, VolatilityCalibrationObject) or value.market_object_id != key
               for key, value in fx_vol_metadata.items()):
            raise ValueError("computed FX volatility report objects are required")
        if any(not isinstance(value, VolatilityCalibrationObject) or value.market_object_id != key
               for key, value in ir_vol_metadata.items()):
            raise ValueError("computed IR volatility report objects are required")
        for key, value in yield_metadata.items():
            curve = getattr(value, "curve", None)
            quote_ids = tuple(getattr(value, "source_quote_ids", ()))
            residuals = tuple(getattr(value, "independent_residuals", ()))
            hashes = tuple(getattr(value, "source_hashes", ()))
            if (not isinstance(curve, YieldCalibration) or curve.curve_id != key
                    or getattr(value, "recipe", None) != "direct-zero"
                    or not quote_ids or len(quote_ids) != len(residuals)
                    or any(abs(error) > 1e-10 for error in residuals)
                    or not hashes):
                raise ValueError("source-bound computed yield curve metadata is required")
        for curve_id, rows in helper_cashflows.items():
            if not isinstance(rows, tuple):
                raise ValueError("computed helper cash-flow rows must be typed tuples")
            if not rows:
                if yield_metadata[curve_id].recipe != "direct-zero":
                    raise ValueError("empty helper cash-flow rows require a source-proven direct-zero curve")
            elif (yield_metadata[curve_id].recipe == "direct-zero"
                  or any(not isinstance(row, CalibrationCashflow)
                         or row.market_object_id != curve_id for row in rows)):
                raise ValueError("complete computed helper cash-flow rows are required")
