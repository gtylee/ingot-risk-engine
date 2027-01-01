"""Bind source-configured LGM scenario metadata and aggregation reports."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.ore_exposure_paths import OreExposureGeneratedPaths
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import NativeMporFlowDepths
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.exposure.kernels import DiscountedMarkCube, TradeMarkCube
from ingot.conventions.indices import make_index
from ingot.ore_definitions._grid import _calendar, _calendar_name_from_ore_tokens, _day_counter
from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, stream_aggregation_scenario_data_report,
)
from ingot.reports.chunks import ReportChunks, gzip_report, text_chunks
from ingot.reports.ore_cube import stream_ore_serialized_cube
from ingot.reports.ore_cube_flows import render_ore_cube_with_flows
from ingot.scenario_identity import canonical_day_counter


def _generator_xml(raw: bytes, process, *, paired: bool = False) -> str:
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
        raise ValueError("scenario publication requires no stored flows or credit states")
    lag = source_parameters.findtext("CloseOutLag")
    for key, value in (
        ("Calendar", calendar), ("DayCounter", _day_counter(process.day_counter).name()),
        ("Grid", process.grid), ("Sequence", process.sequence), ("Seed", str(process.seed)),
        ("Samples", str(process.samples)), ("Ordering", process.ordering),
        ("DirectionIntegers", process.direction_integers),
        *((("CloseOutLag", lag.strip()),) if paired and lag else ()),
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


def _aggregation_periods(name, dates):
    index = make_index(name)
    rows = []
    for day in dates:
        fixing = index.fixingCalendar().adjust(ql.Date.from_date(day), ql.Following)
        if not index.isValidFixingDate(fixing):
            raise ValueError(f"configured aggregation index has nonstandard fixing date {name}")
        value_date = index.valueDate(fixing)
        maturity = index.maturityDate(value_date)
        accrual = index.dayCounter().yearFraction(value_date, maturity)
        rows.append((day, _pydate(value_date), _pydate(maturity), accrual))
    return tuple(rows)


def bind_lgm_aggregation_values(market, raw: bytes, valuation_dates, *,
                                max_cells: int | None = None,
                                _periods=_aggregation_periods) -> AggregationScenarioReportValues:
    paths = market.paths
    dates = tuple(valuation_dates)
    date_index = {day: index for index, day in enumerate(paths.grid.calendar_dates)}
    if (not dates or any(day not in date_index for day in dates)
            or tuple(sorted(set(dates))) != dates
            or dates[0] <= paths.grid.calendar_dates[0]):
        raise ValueError("aggregation scenario dates must be an ordered default-date subset")
    root = ET.fromstring(raw)
    names = _unique_names(root, "./Market/AggregationScenarioDataIndices/Index")
    codes = _unique_names(root, "./Market/AggregationScenarioDataCurrencies/Currency")
    selected_fx = sorted(set(codes) - {market.measure_currency})
    if max_cells is not None and len(dates) * len(paths.path_ids) * (len(names) + len(selected_fx) + 1) > max_cells:
        raise ValueError("aggregation scenario dimensions exceed the selected source support")
    if set(names) - set(market.projection_curves):
        raise ValueError("aggregation scenario index is not bound to a selected projection role")
    values = {}
    keys = []
    # ORE AggregationScenarioData keys have type/qualifier sorted ordering.
    for name in sorted(names):
        rows = [market.forward_rate(name, *period) for period in _periods(name, dates)]
        keys.append((0, name))
        values[name] = np.vstack(rows)
    for currency in selected_fx:
        keys.append((1, currency))
        values[currency] = np.vstack([
            market.fx_spot(currency, market.measure_currency, day) for day in dates])
    keys.append((2, ""))
    values[""] = paths.numeraires[market.measure_currency][[date_index[day] for day in dates]]
    return AggregationScenarioReportValues(
        dates, paths.path_ids, tuple(keys), tuple(values.items()))


def stream_lgm_simulation_artifacts(
    generated: OreExposureGeneratedPaths,
    market: LgmScenarioMarket,
    cube: DiscountedMarkCube,
    assembly: ExposureMarketAssembly,
    *, process=None, closeout_raw_cube: TradeMarkCube | NativeRawCloseoutCube | None = None,
    double_precision: bool = False, flow_depths: NativeMporFlowDepths | None = None,
    aggregation_values: AggregationScenarioReportValues | None = None,
) -> tuple[ReportChunks, ReportChunks]:
    """Bind source-selected LGM paths and serialize their native scenario cube.

    A source-validated marginal supplies its resolved process metadata, since
    the strict ordinary model parser rejects active trailing asset factors.
    In either case raw source hashes and path identities must match.
    """
    raw = assembly.source_files["simulationFile"].read_bytes()
    digest = sha256(raw).hexdigest()
    paths = market.paths
    if (assembly.simulation_source.source_sha256 != digest
            or dict(generated.source_sha256).get("simulation_xml") != digest
            or generated.scenarios is not paths):
        raise ValueError("scenario artifacts differ from computed source LGM run")
    if aggregation_values is None:
        aggregation_values = lambda: bind_lgm_aggregation_values(market, raw, cube.dates[1:])
    return _stream_bound_lgm_artifacts(
        assembly, cube, raw, paths.identity, paths.grid, generated.stream_seed,
        aggregation_values, process=process, closeout_raw_cube=closeout_raw_cube,
        double_precision=double_precision, flow_depths=flow_depths)


def stream_lgm_population_artifacts(population, cube, assembly, *, aggregation_values,
                                    flow_depths=None, closeout_raw_cube=None, process=None):
    """Serialize the already validated compact outputs without full union states."""
    raw = assembly.source_files["simulationFile"].read_bytes()
    digest = sha256(raw).hexdigest()
    if (assembly.simulation_source.source_sha256 != digest
            or dict(population.source_sha256).get("simulation_xml") != digest):
        raise ValueError("scenario artifacts differ from computed source population")
    return _stream_bound_lgm_artifacts(
        assembly, cube, raw, population.identity, population.grid, population.stream_seed,
        aggregation_values, process=process, closeout_raw_cube=closeout_raw_cube,
        flow_depths=flow_depths)


def _stream_bound_lgm_artifacts(assembly, cube, raw, identity, grid, stream_seed,
                                aggregation_values, *, process=None, closeout_raw_cube=None,
                                double_precision=False, flow_depths=None):
    if process is None:
        process = parse_ore_simulation_model(raw).process
    cube_dates = cube.dates[1:]
    path_dates = grid.calendar_dates
    path_date_set = set(path_dates)
    if (cube.identity != identity or not cube.dates
            or cube.dates[0] != path_dates[0] or not cube_dates
            or any(day not in path_date_set for day in cube.dates)
            or tuple(sorted(set(cube_dates))) != cube_dates
            or len(cube.path_ids) != process.samples or cube.path_ids != identity.path_ids
            or process.seed != stream_seed
            or canonical_day_counter(process.day_counter) != grid.model_clock):
        raise ValueError("source LGM simulation reports require source dates and complete samples")
    simulation = assembly.report_request.active_by_name.get("simulation")
    flag = simulation.parameter("storeFlows", "N") if simulation is not None else "N"
    if flag not in {"Y", "N"} or (flag == "Y") != (flow_depths is not None):
        raise ValueError("scenario publication requires source-selected and generated MPOR flow depths")
    xml = _generator_xml(raw, process, paired=closeout_raw_cube is not None)
    if flow_depths is not None:
        if (not isinstance(flow_depths, NativeMporFlowDepths)
                or double_precision or flow_depths.paired != (closeout_raw_cube is not None)):
            raise ValueError("stored flows require a native float32 cube with matching paired layout")
        if closeout_raw_cube is None:
            sparse = render_ore_cube_with_flows(cube, flow_depths.bind(cube), scenario_generator_xml=xml)
            cube_report = ReportChunks(lambda: text_chunks((sparse,)))
        else:
            cube_report = stream_ore_serialized_cube(
                cube, scenario_generator_xml=xml, closeout_raw_cube=closeout_raw_cube,
                paired_flow_depths=flow_depths.bind(cube))
    else:
        cube_report = stream_ore_serialized_cube(
            cube, scenario_generator_xml=xml,
            closeout_raw_cube=closeout_raw_cube, double_precision=double_precision)
    if callable(aggregation_values):
        aggregation_values = aggregation_values()
    if (aggregation_values.observation_dates != cube_dates
            or aggregation_values.path_ids != cube.path_ids):
        raise ValueError("aggregation report coordinates differ from the source cube")
    aggregation = stream_aggregation_scenario_data_report(aggregation_values)
    return gzip_report(cube_report, compresslevel=1), aggregation


def render_lgm_simulation_artifacts(
    generated: OreExposureGeneratedPaths, market: LgmScenarioMarket,
    cube: DiscountedMarkCube, assembly: ExposureMarketAssembly, *, process=None, closeout_raw_cube: TradeMarkCube | NativeRawCloseoutCube | None = None,
) -> tuple[bytes, bytes]:
    """Materialize source-bound reports for in-memory consumers."""
    stream, aggregation = stream_lgm_simulation_artifacts(
        generated, market, cube, assembly, process=process, closeout_raw_cube=closeout_raw_cube)
    return b"".join(stream.iter_bytes()), b"".join(aggregation.iter_bytes())
