"""Source-faithful bounded ORE curves.csv request over an already built market.

This module never bootstraps curves or edits a market selection. Unsupported
requested objects fail before a partial CSV can be returned.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Mapping
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.market_types import BuiltMarket
from ingot.reports.schema import csv_report, format_number, number


class UnsupportedCurvesReport(ValueError):
    """The complete selected ORE curve report cannot be made from this market."""


@dataclass(frozen=True, slots=True)
class CurvesRequest:
    configuration: str
    grid: str
    calendar: str = "TARGET"
    output_todays_market_calibration: bool = True

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, str]) -> "CurvesRequest":
        allowed = {"active", "configuration", "grid", "calendar", "outputFileName",
                   "outputTodaysMarketCalibration", "todaysMarketCalibrationPrecision"}
        extra = set(parameters) - allowed
        if extra:
            raise UnsupportedCurvesReport(f"unrepresented curves parameter(s): {sorted(extra)}")
        if parameters.get("active", "N").upper() != "Y":
            raise UnsupportedCurvesReport("curves analytic is not active")
        calibration = parameters.get("outputTodaysMarketCalibration", "Y").upper()
        if calibration not in {"Y", "N"}:
            raise UnsupportedCurvesReport("invalid outputTodaysMarketCalibration flag")
        if "todaysMarketCalibrationPrecision" in parameters:
            precision = parameters["todaysMarketCalibrationPrecision"]
            if not precision.isdecimal() or int(precision) < 1:
                raise UnsupportedCurvesReport("invalid todaysMarketCalibrationPrecision")
        return cls(parameters.get("configuration", "default"),
                   parameters.get("grid", "240,1M"), parameters.get("calendar", "TARGET"),
                   calibration == "Y")


def _selected_columns(config_xml: bytes | str, configuration: str
                      ) -> tuple[tuple[str, str, str], ...]:
    root = ET.fromstring(config_xml)
    node = root.find(f"./Configuration[@id='{configuration}']")
    if node is None:
        raise UnsupportedCurvesReport(f"curves configuration {configuration!r} is absent")
    sections = (
        ("DiscountingCurvesId", "DiscountingCurves", "DiscountingCurve", "currency", "discount"),
        ("YieldCurvesId", "YieldCurves", "YieldCurve", "name", "yield"),
        ("IndexForwardingCurvesId", "IndexForwardingCurves", "Index", "name", "index"),
        ("ZeroInflationIndexCurvesId", "ZeroInflationIndexCurves", "ZeroInflationIndexCurve", "name", "inflation"),
        ("DefaultCurvesId", "DefaultCurves", "DefaultCurve", "name", "credit"),
    )
    result: list[tuple[str, str, str]] = []
    for selector, section, tag, attribute, role in sections:
        identifier = (node.findtext(selector) or "").strip()
        if not identifier and configuration == "default":
            # TodaysMarketParameters installs default object IDs before reading
            # the source Configuration node, then overlays explicit IDs.
            identifier = "default"
        if not identifier:
            continue
        mappings = root.find(f"./{section}[@id='{identifier}']")
        if mappings is None:
            if configuration == "default" and identifier == "default":
                continue
            raise UnsupportedCurvesReport(f"selected {section} section {identifier!r} is absent")
        role_entries: list[tuple[str, str, str]] = []
        for child in mappings:
            if child.tag != tag:
                raise UnsupportedCurvesReport(f"unrecognized {section} entry {child.tag!r}")
            name, reference = child.get(attribute, "").strip(), (child.text or "").strip()
            if not name or not reference:
                raise UnsupportedCurvesReport(f"incomplete {section} mapping")
            role_entries.append((role, name, reference))
        # TodaysMarketParameters stores each role's mappings in std::map.
        # ReportWriter iterates that map, irrespective of source XML order.
        result.extend(sorted(role_entries, key=lambda entry: entry[1]))
    if not result:
        raise UnsupportedCurvesReport("selected configuration has no curve report objects")
    if len({name for _, name, _ in result}) != len(result):
        raise UnsupportedCurvesReport("curve report names are not unique")
    return tuple(result)


def _grid(asof: date, spec: CurvesRequest) -> tuple[tuple[str, date], ...]:
    match = re.fullmatch(r"([1-9][0-9]*),([1-9][0-9]*)([MWY])", spec.grid)
    if not match or spec.calendar != "TARGET":
        raise UnsupportedCurvesReport("only bounded uniform TARGET curves grids are supported")
    count, spacing, unit = int(match[1]), int(match[2]), match[3]
    if count > 240 or spacing > 12:
        raise UnsupportedCurvesReport("curve report grid exceeds the bounded slice")
    ql_unit = {"M": ql.Months, "W": ql.Weeks, "Y": ql.Years}[unit]
    start = ql.Date(asof.day, asof.month, asof.year)
    calendar = ql.TARGET()
    result: list[tuple[str, date]] = []
    previous = asof
    for index in range(1, count + 1):
        tenor = ql.Period(index * spacing, ql_unit).normalized()
        sampled = calendar.advance(start, tenor, ql.Following, False)
        day = date(sampled.year(), sampled.month(), sampled.dayOfMonth())
        # ORE DateGrid drops tenors that adjust onto an already sampled date.
        if day < previous:
            raise UnsupportedCurvesReport("calendar-adjusted curve dates are not monotonic")
        if day > previous:
            result.append((str(tenor), day))
            previous = day
    if not result:
        raise UnsupportedCurvesReport("curve report grid has no future dates")
    return tuple(result)


def render_requested_curves(asof: date, request: CurvesRequest, market_config_xml: bytes | str,
                            market: BuiltMarket, *, built_configuration: str) -> str:
    """Return the complete curves.csv for supported selected objects only.

    The caller must separately handle ORE's optional market-calibration report;
    ``output_todays_market_calibration`` is retained on the request for that gate.
    """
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
        curve = (market.discount_curves.get(name) if role == "discount"
                 else market.forwarding_curves.get(name))
        if curve is None or market.provenance.get(provenance_key, {}).get("curve_id") != parts[2]:
            raise UnsupportedCurvesReport(f"requested {role} curve {name!r} has no matching built source")
        if role == "discount" and parts[1] != name:
            raise UnsupportedCurvesReport(f"discount currency differs from source {reference!r}")
        curves[name] = curve
    dates = _grid(asof, request)
    rows: list[tuple[str, ...]] = []
    for tenor, sampled in dates:
        qdate = ql.Date(sampled.day, sampled.month, sampled.year)
        values = []
        for _, name, _ in selected:
            try:
                value = number(float(curves[name].discount(qdate)), name)
                if value <= 0:
                    raise ValueError("nonpositive discount factor")
                values.append(format_number(value, 15))
            except Exception as exc:
                raise UnsupportedCurvesReport(f"could not sample curve {name!r} on {sampled}") from exc
        rows.append((tenor, sampled.isoformat(), *values))
    return csv_report(("Tenor", "Date", *(name for _, name, _ in selected)), rows)
