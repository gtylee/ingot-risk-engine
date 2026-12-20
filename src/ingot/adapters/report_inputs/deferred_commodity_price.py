"""Report evidence for source-selected direct commodity prices, without publishing a CSV."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

from ingot.adapters.exposure_calendar_guard import exposure_calendar_source
from ingot.adapters.market_inputs.ore_commodity_calibration import build_commodity_price_calibration
from ingot.adapters.ore_calendar_adjustments import parse_calendar_adjustments
from ingot.adapters.ore_equity_source_xml import source_boolean, unique_node
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationEvidence, CalibrationFamily, CalibrationObject,
)
from ingot.adapters.report_inputs.source_commodity_calibration_demand import (
    commodity_demands, commodity_reference,
)
from ingot.conventions.calendar_adjustments import CalendarAdjustment


def _spot_window(asof: date, spot: date, adjustments: tuple[CalendarAdjustment, ...]) -> dict:
    # Dated outright forwards are not rolled. The only calendar-derived dates
    # are those consulted by T+2 spot. Reject *all* source edits on that window,
    # even if a particular alias might not affect this currency.
    if spot <= asof:
        raise ValueError("commodity spot date must follow as-of")
    if any(asof <= date.fromisoformat(day) <= spot
           for _, holidays, business_days in adjustments for day in (*holidays, *business_days)):
        raise ValueError("source calendarAdjustment intersects the commodity T+2 spot window")
    return {"asof": asof.isoformat(), "spot_date": spot.isoformat(),
            "source_adjustment_dates_outside_window": True}


def deferred_commodity_price_evidence(assembly: ExposureMarketAssembly, source: ET.Element) -> dict | None:
    """Measure outright price details only; no claim of commodity pricing/model coverage."""
    sources = assembly.source_files
    precision = 8
    try:
        assembly.assert_sources_unchanged()
        lazy = unique_node(source, "./Setup/Parameter[@name='lazyMarketBuilding']")
        if lazy is not None and (len(lazy) or set(lazy.attrib) != {"name"}
                                 or not source_boolean((lazy.text or "").strip(), "lazyMarketBuilding")):
            raise ValueError("deferred commodity price evidence requires a simple lazy market selection")
        if source.findall("./Analytics/Analytic[@type='curves']"
                          "/Parameter[@name='todaysMarketCalibrationPrecision']"):
            raise ValueError("deferred commodity price evidence requires default native precision")
        role = assembly.roles["simulation"].selector
        if role.requested_configuration != role.selected_configuration:
            raise ValueError("deferred commodity price evidence requires the exact simulation market role")
        simulation = ET.parse(sources["simulationFile"]).getroot()
        demand = tuple(item for item in commodity_demands(
            simulation, market_configuration=role.selected_configuration) if item.section == "CommodityCurves")
        if not demand:
            return None
        market = ET.parse(sources["marketConfigFile"]).getroot()
        config = ET.parse(sources["curveConfigFile"]).getroot()
        calendar_path = sources.get("calendarAdjustment")
        calendar_bytes, bound = exposure_calendar_source(calendar_path, entrypoint=assembly.entrypoint)
        if calendar_path is not None and (not bound or calendar_bytes is None):
            raise ValueError("deferred commodity price evidence requires preflight-bound calendarAdjustment")
        adjustments = (() if calendar_bytes is None else parse_calendar_adjustments(
            calendar_bytes, strict_iso_dates=True, exact_native_names=True))
    except (ET.ParseError, KeyError, OSError, ValueError) as exc:
        return {"objects": (), "blockers": (str(exc),)}

    selected: dict[str, list[tuple[str, str]]] = {}
    blockers = []
    for item in demand:
        try:
            ref = commodity_reference(market, item)
        except ValueError as exc:
            blockers.append(f"{item.configuration}/{item.name}: {exc}")
        else:
            selected.setdefault(ref, []).append((item.configuration, item.name))

    objects = []
    for reference, consumers in sorted(selected.items()):
        try:
            price = build_commodity_price_calibration(config, sources["marketDataFile"], assembly.asof, reference)
            (spot,) = (p.date for p in price.pillars if p.quote_id.startswith("COMMODITY/PRICE/"))
            calendar_window = _spot_window(assembly.asof, spot, adjustments)
            evidence = CalibrationEvidence(CalibrationObject(CalibrationFamily.COMMODITY, reference), price)
            rows = evidence.wire_rows(precision=precision)
        except (ArithmeticError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            blockers.append(f"{reference}: {exc}")
        else:
            objects.append({"reference": reference, "wire_key": evidence.key.wire_key,
                            "consumers": tuple(consumers), "calendar_window": calendar_window,
                            "source_quote_ids": tuple(p.quote_id for p in price.pillars),
                            "row_count": len(rows), "rows": rows})
    assembly.assert_sources_unchanged()
    return {"scope": "source-selected direct dated commodity prices only; no canonical CSV publication",
            "precision": precision, "objects": tuple(objects), "blockers": tuple(blockers),
            "source_sha256": {**{key: assembly.source_sha256[key] for key in
                                  ("oreXml", "curveConfigFile", "marketConfigFile", "marketDataFile",
                                   "calendarAdjustment") if key in assembly.source_sha256},
                              "simulationFile": assembly.simulation_source.source_sha256}}
