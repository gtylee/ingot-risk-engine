"""Typed volatility calibration metadata and generic ORE row rendering."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ingot.reports.schema import csv_report, name


CalibrationRowType = Literal["string", "bool"]


@dataclass(frozen=True, slots=True)
class VolatilityCalibrationObject:
    """Static metadata emitted by ORE, with source quote evidence attached."""

    market_object_type: Literal["fxVol", "irVol"]
    market_object_id: str
    source_quote_ids: tuple[str, ...]
    source_quote_values: tuple[float, ...]
    source_hashes: tuple[tuple[str, str], ...]
    fields: tuple[tuple[str, CalibrationRowType, str | bool], ...]

    def __post_init__(self) -> None:
        if self.market_object_type not in {"fxVol", "irVol"}:
            raise ValueError("unsupported volatility calibration object type")
        name(self.market_object_id, "market object ID")
        quote_ids, quote_values = tuple(self.source_quote_ids), tuple(self.source_quote_values)
        if not quote_ids or len(quote_ids) != len(quote_values) or len(set(quote_ids)) != len(quote_ids):
            raise ValueError("volatility calibration needs unique computed source quotes")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
               not 0.0 < float(value) < 10.0 for value in quote_values):
            raise ValueError("source volatility quotes must be positive and finite")
        hashes = tuple(self.source_hashes)
        if not hashes or any(not name(key, "source file") or len(digest) != 64 for key, digest in hashes):
            raise ValueError("source-bound volatility calibration hashes are incomplete")
        fields = tuple(self.fields)
        seen = set()
        for key, kind, value in fields:
            name(key, "calibration result ID")
            if key in seen or kind not in {"string", "bool"}:
                raise ValueError("duplicate or unsupported volatility report field")
            if kind == "string" and (not isinstance(value, str) or not value):
                raise ValueError("volatility report string must be nonempty")
            if kind == "bool" and type(value) is not bool:
                raise ValueError("volatility report boolean is invalid")
            seen.add(key)
        expected_fx = ("dayCounter", "calendar", "atmType", "deltaType",
                       "longTermAtmType", "longTermDeltaType", "switchTenor",
                       "riskReversalInFavorOf", "butterflyStyle", "isArbitrageFree")
        expected_ir = ("dayCounter", "calendar", "isArbitrageFree", "volatilityType")
        expected = expected_fx if self.market_object_type == "fxVol" else expected_ir
        if tuple(key for key, _, _ in fields) != expected:
            raise ValueError("volatility metadata does not match native static row manifest")
        object.__setattr__(self, "source_quote_ids", quote_ids)
        object.__setattr__(self, "source_quote_values", tuple(float(v) for v in quote_values))
        object.__setattr__(self, "source_hashes", hashes)
        object.__setattr__(self, "fields", fields)


def render_volatility_calibration_rows(
    objects: tuple[VolatilityCalibrationObject, ...], *,
    required_fx_ids: tuple[str, ...] = ("EURGBP",),
    required_ir_ids: tuple[str, ...] = (
        "SwaptionVolatility/EUR/EUR_SWPTN", "SwaptionVolatility/GBP/GBP_SWPTN"),
) -> str:
    """Render native static rows in ORE FX-then-IR object map order."""
    objects = tuple(objects)
    if (any(not isinstance(obj, VolatilityCalibrationObject) for obj in objects)
            or {o.market_object_id for o in objects if o.market_object_type == "fxVol"} != set(required_fx_ids)
            or {o.market_object_id for o in objects if o.market_object_type == "irVol"} != set(required_ir_ids)
            or len({o.market_object_id for o in objects}) != len(objects)):
        raise ValueError("complete computed FX and IR volatility manifest is required")
    ordered = sorted((o for o in objects if o.market_object_type == "fxVol"),
                     key=lambda o: o.market_object_id)
    ordered += sorted((o for o in objects if o.market_object_type == "irVol"),
                      key=lambda o: o.market_object_id)
    rows = []
    for obj in ordered:
        for result_id, kind, value in obj.fields:
            rendered = ("true" if value else "false") if kind == "bool" else str(value)
            rows.append((obj.market_object_type, obj.market_object_id, result_id,
                         "", "", "", kind, rendered))
    return csv_report(("MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1",
                       "ResultKey2", "ResultKey3", "ResultType", "ResultValue"), rows)
