"""Bind source-configured scenario metadata and aggregation data for CCS."""
from __future__ import annotations

from datetime import date
import gzip
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.exposure_ccs_xva import ExposureCCSXvaRun
from ingot.conventions.indices import make_index
from ingot.ore_definitions._grid import _calendar, _calendar_name_from_ore_tokens, _day_counter
from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, render_aggregation_scenario_data_report,
)
from ingot.reports.ore_cube import render_ore_serialized_cube


def _generator_xml(raw: bytes) -> str:
    process = parse_ore_simulation_model(raw).process
    aliases = _calendar_name_from_ore_tokens(process.calendar)
    if aliases is None:
        raise ValueError("unresolved source process calendar")
    names = tuple(_calendar(token).name() for token in aliases.split(","))
    calendar = names[0] if len(names) == 1 else f"JoinHolidays({', '.join(names)})"
    simulation = ET.Element("Simulation")
    parameters = ET.SubElement(simulation, "Parameters")
    source_parameters = ET.fromstring(raw).find("./Parameters")
    if source_parameters is None:
        raise ValueError("source simulation parameters are missing")
    if (source_parameters.findtext("storeFlows", "N").strip().upper() != "N"
            or source_parameters.findtext("storeCreditStateNPVs", "0").strip() != "0"):
        raise ValueError("depth-one scenario publication requires no stored flows or credit states")
    for key, value in (
        ("Calendar", calendar), ("DayCounter", _day_counter(process.day_counter).name()),
        ("Grid", process.grid), ("Sequence", process.sequence), ("Seed", str(process.seed)),
        ("Samples", str(process.samples)), ("Ordering", process.ordering),
        ("DirectionIntegers", process.direction_integers),
        ("MporMode", source_parameters.findtext("MporMode", "ActualDate").strip()),
    ):
        ET.SubElement(parameters, key).text = value
    return ET.tostring(simulation, encoding="unicode")


def _unique_names(root, path):
    values = tuple((node.text or "").strip() for node in root.findall(path))
    if any(not name for name in values) or len(set(values)) != len(values):
        raise ValueError("aggregation scenario source selection must be unique and nonempty")
    return values


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _aggregation_values(run: ExposureCCSXvaRun, raw: bytes) -> AggregationScenarioReportValues:
    market = run.market_run.pricing_market
    paths = market.paths
    dates = paths.grid.calendar_dates[1:]
    root = ET.fromstring(raw)
    names = _unique_names(root, "./Market/AggregationScenarioDataIndices/Index")
    codes = _unique_names(root, "./Market/AggregationScenarioDataCurrencies/Currency")
    if set(names) - set(market.projection_curves):
        raise ValueError("aggregation scenario index is not bound to a selected projection role")
    values = {}
    keys = []
    # ORE AggregationScenarioData keys have type/qualifier sorted ordering.
    for name in sorted(names):
        index = make_index(name)
        rows = []
        for day in dates:
            fixing = index.fixingCalendar().adjust(ql.Date.from_date(day), ql.Following)
            if not index.isValidFixingDate(fixing):
                raise ValueError(f"configured aggregation index has nonstandard fixing date {name}")
            value_date = index.valueDate(fixing)
            maturity = index.maturityDate(value_date)
            accrual = index.dayCounter().yearFraction(value_date, maturity)
            rows.append(market.forward_rate(name, day, _pydate(value_date), _pydate(maturity), accrual))
        keys.append((0, name))
        values[name] = np.vstack(rows)
    for currency in sorted(set(codes) - {market.measure_currency}):
        keys.append((1, currency))
        values[currency] = np.vstack([
            market.fx_spot(currency, market.measure_currency, day) for day in dates])
    keys.append((2, ""))
    values[""] = paths.numeraires[market.measure_currency][1:]
    return AggregationScenarioReportValues(
        dates, paths.path_ids, tuple(keys), tuple(values.items()))


def render_ccs_simulation_artifacts(run: ExposureCCSXvaRun,
                                    assembly: ExposureMarketAssembly) -> tuple[bytes, bytes]:
    """Serialize the validated path identity and selected source aggregation data."""
    raw = assembly.source_files["simulationFile"].read_bytes()
    digest = sha256(raw).hexdigest()
    if (run.entrypoint != assembly.entrypoint
            or assembly.simulation_source.source_sha256 != digest
            or dict(run.market_run.generated_paths.source_sha256).get("simulation_xml") != digest):
        raise ValueError("scenario artifact source lineage differs from computed CCS path run")
    cube = render_ore_serialized_cube(run.discounted_cube, scenario_generator_xml=_generator_xml(raw))
    aggregation = render_aggregation_scenario_data_report(_aggregation_values(run, raw))
    return gzip.compress(cube.encode("utf-8"), compresslevel=1, mtime=0), aggregation
