"""Assemble report-ready curve values from an explicitly selected source market."""
from __future__ import annotations

from datetime import date
import QuantLib as ql

from ingot.market_types import BuiltMarket
from ingot.reports.curves import CurveReportColumn, CurveReportValues
from ingot.reports.ore_curves_request import (
    CurvesRequest, UnsupportedCurvesReport, _grid, _selected_columns,
)


def build_requested_curve_report_values(
    asof: date,
    request: CurvesRequest,
    market_config_xml: bytes | str,
    market: BuiltMarket,
    *,
    built_configuration: str,
) -> CurveReportValues:
    """Resolve selected market curves and sample report dates without formatting CSV."""
    if not isinstance(request, CurvesRequest) or not isinstance(market, BuiltMarket):
        raise TypeError("typed curves request and built market required")
    if request.output_todays_market_calibration:
        raise UnsupportedCurvesReport("requested todays-market calibration report is not available")
    if market.asof != asof or request.configuration != built_configuration:
        raise UnsupportedCurvesReport("curve report selection differs from built market selection or asof")
    selected = _selected_columns(market_config_xml, request.configuration)
    curves = {}
    for role, name, reference in selected:
        if role not in {"discount", "index"}:
            raise UnsupportedCurvesReport(f"requested {role} object {name!r} is not in BuiltMarket")
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Yield" or not parts[1] or not parts[2]:
            raise UnsupportedCurvesReport(f"unsupported curve reference {reference!r}")
        provenance_key = f"discount:{name}" if role == "discount" else f"forward:{name}"
        curve = market.discount_curves.get(name) if role == "discount" else market.forwarding_curves.get(name)
        if curve is None or market.provenance.get(provenance_key, {}).get("curve_id") != parts[2]:
            raise UnsupportedCurvesReport(f"requested {role} curve {name!r} has no matching built source")
        if role == "discount" and parts[1] != name:
            raise UnsupportedCurvesReport(f"discount currency differs from source {reference!r}")
        curves[name] = curve
    grid = _grid(asof, request)
    values_by_name = {name: [] for _, name, _ in selected}
    for _, sampled in grid:
        qdate = ql.Date(sampled.day, sampled.month, sampled.year)
        for _, name, _ in selected:
            try:
                value = float(curves[name].discount(qdate))
                if value <= 0:
                    raise ValueError("nonpositive discount factor")
                values_by_name[name].append(value)
            except Exception as exc:
                raise UnsupportedCurvesReport(f"could not sample curve {name!r} on {sampled}") from exc
    columns = tuple(CurveReportColumn(name, tuple(values_by_name[name]))
                    for _, name, _ in selected)
    return CurveReportValues(grid, columns)
