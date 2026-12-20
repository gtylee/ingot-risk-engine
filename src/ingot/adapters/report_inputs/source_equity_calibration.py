"""Publish source-measured equity calibration rows, independent of rate/FX pricing."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.source_equity_curves import (
    SourceEquityAtm, SourceEquityDividend, build_source_equity_atm, build_source_equity_dividend,
    equity_definition, source_equity_forecast_reference,
)
from ingot.adapters.report_inputs.source_calibration_capture import (
    CalibrationCapture, CalibrationEvidence, CalibrationFamily, CalibrationObject,
)
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.source_calibration_yield import YieldReportSelection, yield_calibration
from ingot.adapters.report_inputs.source_equity_demand import EquityReportSelection, equity_report_demand
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS, YieldCalibration, yield_calibration_rows
from ingot.reports.market_calibration_vols import VolatilityCalibrationObject, volatility_calibration_rows
from ingot.reports.schema import csv_report

EQUITY_CALIBRATION_FILENAME = "todaysmarketcalibration_equity_scoped.csv"
_SCOPE = "source-demanded default equity dividends and no-grid ATM volatility details only"
_ARTIFACT = "market_calibration_equity_details"
_BOUNDED_ERRORS = (ValueError, RuntimeError, ArithmeticError, KeyError, OSError)
_SOURCE_ERRORS = (*_BOUNDED_ERRORS, ET.ParseError)


@dataclass(frozen=True, slots=True)
class _PreparedEquity:
    selection: EquityReportSelection
    config: ET.Element
    forecast_reference: str


def _source_hashes(assembly: ExposureMarketAssembly) -> tuple[tuple[str, str], ...]:
    hashes = dict(assembly.source_sha256)
    hashes["simulationFile"] = assembly.simulation_source.source_sha256
    return tuple(sorted(hashes.items()))


def _volatility_metadata(atm: SourceEquityAtm, hashes) -> VolatilityCalibrationObject:
    # Pinned no-grid EquityVolCurve defaults; 'true' is a report sentinel,
    # not an arbitrage test result or certification.
    fields = (
        ("dayCounter", "string", atm.display_day_counter), ("calendar", "string", atm.display_calendar),
        ("atmType", "string", "AtmDeltaNeutral"), ("deltaType", "string", "Fwd"),
        ("longTermAtmType", "string", "AtmDeltaNeutral"), ("longTermDeltaType", "string", "Fwd"),
        ("switchTenor", "string", "na"), ("riskReversalInFavorOf", "string", "na"),
        ("butterflyStyle", "string", "na"), ("isArbitrageFree", "bool", True),
    )
    point = atm.point
    return VolatilityCalibrationObject("eqVol", atm.reference.rsplit("/", 1)[1],
        (point.quote_id,), (point.volatility,), hashes, fields)


def _dividend_detail(data: SourceEquityDividend, selection: EquityReportSelection, asof) -> YieldCalibration:
    manifest = YieldReportSelection("EquityCurves", selection.name, data.reference)
    # The bound QuantLib handle refuses dates past its verified horizon.
    return yield_calibration(manifest, data.curve, (), asof, no_helpers=True)


def _artifact(*, hashes, blockers, filename=None, count=None, objects=()) -> dict:
    return {
        "name": _ARTIFACT, "analytic": "curves", "requested": True,
        "status": "PARTIAL" if filename and blockers else "COMPLETE" if filename else "UNSUPPORTED",
        "output_files": (filename,) if filename else (), "row_count": count, "scope": _SCOPE,
        "blockers": tuple(blockers), "objects": tuple(objects), "source_sha256": dict(hashes),
    }


def build_source_equity_calibration(
    assembly: ExposureMarketAssembly, *, precision: int, capture: CalibrationCapture | None = None,
    bound_calendars: bool = False,
) -> tuple[dict[str, str], tuple[dict[str, object], ...]]:
    """Return a separately scoped report and manifest; never change core gates."""
    assembly.assert_sources_unchanged()
    if not isinstance(precision, int) or isinstance(precision, bool) or not 0 <= precision <= 15:
        raise ValueError("equity calibration precision must be between zero and fifteen")
    hashes = _source_hashes(assembly)
    paths = assembly.source_files
    try:
        run = ET.parse(assembly.entrypoint).getroot()
        simulation = ET.parse(assembly.simulation_source.path).getroot()
        demand = equity_report_demand(assembly, run, simulation, bound_calendars=bound_calendars)
    except _SOURCE_ERRORS as exc:
        return {}, (_artifact(hashes=hashes, blockers=(str(exc),)),)
    if not demand.requested:
        return {}, ()
    if not demand.selected:
        return {}, (_artifact(hashes=hashes, blockers=demand.blockers),)
    blockers = list(demand.blockers)
    config = ET.parse(paths["curveConfigFile"]).getroot()
    market_file = paths["marketDataFile"]
    prepared = []
    for item in demand.selected:
        try:
            node = equity_definition(config, reference=item.dividend_reference)
            ccy = item.dividend_reference.split("/")[1]
            prepared.append(_PreparedEquity(item, node, source_equity_forecast_reference(node, ccy)))
        except _BOUNDED_ERRORS as exc:
            blockers.append(f"{item.dividend_reference}: {exc}")
    existing = dict(assembly.available_curves)
    if assembly.ccs_calibration_market is not None:
        existing.update(assembly.ccs_calibration_market.curve_objects)
    dividends, volatilities, objects = [], [], []
    with source_curve_ql_state(assembly.asof, at_par_coupons=True):
        for obj in prepared:
            selection = obj.selection
            dividend_ref, vol_ref = selection.dividend_reference, selection.volatility_reference
            try:
                forecast = existing.get(obj.forecast_reference)
                if forecast is None:
                    raise ValueError(f"configured physical forecast {obj.forecast_reference} is not built")
                dividend = build_source_equity_dividend(
                    obj.config, reference=dividend_ref, asof=assembly.asof,
                    forecast_reference=obj.forecast_reference, forecast=forecast, market_file=market_file,
                )
                detail = _dividend_detail(dividend, selection, assembly.asof)
            except _BOUNDED_ERRORS as exc:
                blockers.append(f"{dividend_ref}: {exc}")
                if vol_ref:
                    blockers.append(f"{vol_ref}: selected equity underlying was not built")
                continue
            dividends.append(detail)
            if capture is not None:
                capture.add(CalibrationEvidence(CalibrationObject(CalibrationFamily.DIVIDEND, dividend_ref), detail))
            objects.append({"reference": dividend_ref, "market_object_type": "yieldCurve",
                            "forecast_reference": obj.forecast_reference, "quote_ids": dividend.quote_ids})
            if vol_ref:
                try:
                    atm = build_source_equity_atm(config, reference=vol_ref, dividend=dividend,
                                                  asof=assembly.asof, market_file=market_file)
                    metadata = _volatility_metadata(atm, hashes)
                    volatilities.append(metadata)
                    if capture is not None:
                        capture.add(CalibrationEvidence(
                            CalibrationObject(CalibrationFamily.EQUITY_VOL, vol_ref), metadata))
                    objects.append({"reference": vol_ref, "market_object_type": "eqVol",
                                    "quote_ids": (atm.point.quote_id,),
                                    "node_expiry": atm.point.expiry.isoformat(),
                                    "node_volatility": atm.point.volatility})
                except _BOUNDED_ERRORS as exc:
                    blockers.append(f"{vol_ref}: {exc}")
    assembly.assert_sources_unchanged()
    if not dividends and not volatilities:
        return {}, (_artifact(hashes=hashes, blockers=blockers),)
    yield_rows = yield_calibration_rows(
        tuple(dividends), required_curve_ids=tuple(x.curve_id for x in dividends), precision=precision,
    ) if dividends else ()
    vol_rows = volatility_calibration_rows(tuple(sorted(volatilities, key=lambda x: x.market_object_id)))
    report = csv_report(MARKET_CALIBRATION_COLUMNS, [*yield_rows, *vol_rows])
    return ({EQUITY_CALIBRATION_FILENAME: report},
            (_artifact(hashes=hashes, blockers=blockers, filename=EQUITY_CALIBRATION_FILENAME,
                       count=len(yield_rows) + len(vol_rows), objects=objects),))
