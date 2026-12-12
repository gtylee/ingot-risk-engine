"""Add a scoped native-format commodity calibration companion without pricing trades."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.ore_commodity_calibration import (
    build_commodity_price_calibration, build_commodity_volatility_calibration,
)
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily, CalibrationObject,
)
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.source_commodity_calibration_demand import (
    CommodityDemand, commodity_demands, commodity_reference,
)
from ingot.reports.commodity_calibration import render_commodity_calibration_details

_FILENAME = "todaysmarketcalibration_commodity_scoped.csv"


def _artifact(report: str | None, blockers: list[str], objects: list[dict], hashes: tuple) -> dict:
    return {
        "name": "market_calibration_commodity_details", "analytic": "curves", "requested": True,
        "status": "PARTIAL" if report and blockers else "COMPLETE" if report else "UNSUPPORTED",
        "output_files": (_FILENAME,) if report else (),
        "row_count": report.count("\n") - 1 if report else None,
        "blockers": tuple(blockers),
        "scope": "source-demanded Direct Linear commodity prices and absolute Black nodes; "
                 "not commodity pricing, helper cashflows, or the full native calibration report",
        "objects": tuple(objects), "source_hashes": dict(hashes),
    }


def publish_source_commodity_calibration(
    assembly: ExposureMarketAssembly, *, precision: int, capture: CalibrationCapture | None = None,
) -> tuple[dict[str, str], tuple[dict, ...]]:
    """Report only measured source-demanded objects and explicitly retain gaps."""
    sources = assembly.source_files
    hashes = tuple((key, assembly.source_sha256[key]) for key in
                   ("curveConfigFile", "marketConfigFile", "marketDataFile"))
    hashes += (("simulationFile", assembly.simulation_source.source_sha256),)
    try:
        source = ET.parse(assembly.entrypoint).getroot()
        market = ET.parse(sources["marketConfigFile"]).getroot()
        simulation = ET.parse(sources["simulationFile"]).getroot()
        selectors = source.findall("./Setup/Parameter[@name='lazyMarketBuilding']")
        lazy = ("true" if not selectors else (selectors[0].text or "").strip().casefold())
        if len(selectors) > 1 or lazy not in {"true", "yes", "y", "1", "false", "no", "n", "0"}:
            raise ValueError("ambiguous source lazyMarketBuilding commodity scope")
        eager = lazy in {"false", "no", "n", "0"}
        demand = commodity_demands(
            simulation,
            market_configuration=assembly.roles["simulation"].selector.selected_configuration,
        )
        if not demand and not (eager and (market.findall("CommodityCurves")
                                         or market.findall("CommodityVolatilities"))):
            return {}, ()
        if eager:
            raise ValueError("eager commodity market calibration selection is outside scope")
        if "calendarAdjustment" in sources:
            raise ValueError("explicit source calendar adjustments are outside commodity calibration scope")
        config = ET.parse(sources["curveConfigFile"]).getroot()
    except (ET.ParseError, KeyError, OSError, ValueError) as exc:
        return {}, (_artifact(None, [str(exc)], [], hashes),)

    blockers = []
    requests: dict[str, list[CommodityDemand]] = {}
    for requested in demand:
        try:
            reference = commodity_reference(market, requested)
        except ValueError as exc:
            blockers.append(f"{requested.section}/{requested.configuration}/{requested.name}: {exc}")
        else:
            requests.setdefault(reference, []).append(requested)

    prices, vols, evidence = [], [], []
    for reference, consumers in sorted(requests.items()):
        record = {
            "reference": reference,
            "consumers": tuple({"configuration": d.configuration, "name": d.name} for d in consumers),
        }
        try:
            if reference.startswith("Commodity/"):
                price = build_commodity_price_calibration(
                    config, sources["marketDataFile"], assembly.asof, reference)
                prices.append(price)
                if capture is not None:
                    capture.add(CalibrationEvidence(
                        CalibrationObject(CalibrationFamily.COMMODITY, reference), price))
                record.update({
                    "economics": "dated outright",
                    "pillar_count": len(price.pillars),
                    "day_counter": price.day_counter,
                    "source_quote_ids": tuple(p.quote_id for p in price.pillars),
                })
            else:
                vol = build_commodity_volatility_calibration(
                    config, sources["marketDataFile"], assembly.asof, reference)
                vols.append(vol)
                if capture is not None:
                    capture.add(CalibrationEvidence(
                        CalibrationObject(CalibrationFamily.COMMODITY_VOL, reference), vol))
                record.update({
                    "economics": "absolute-strike Black variance",
                    "node_count": len(vol.nodes),
                    "nodes": tuple({
                        "expiry": p.expiry.isoformat(), "strike": p.strike,
                        "quote_id": p.quote_id, "volatility": p.volatility,
                    } for p in vol.nodes),
                    "arbitrage_grid_tested": False,
                })
            evidence.append(record)
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
            blockers.append(f"{reference}: {exc}")
    report = render_commodity_calibration_details(tuple(prices), tuple(vols), precision=precision) if (
        prices or vols) else None
    return ({_FILENAME: report} if report else {}), (_artifact(report, blockers, evidence, hashes),)
