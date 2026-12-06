"""Pinned ORE-format simulation intermediates for MinimalSetup diagnostics.

Serialization conventions follow ORE commit bf423b2b: cube_io.cpp,
aggregationscenariodata.hpp, scenariogeneratordata.cpp, and
amcvaluationengine.cpp. These files are generated from the typed calibrated
path run; their presence does not establish native numerical acceptance.
"""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, NpvCubeReportValues,
    render_aggregation_scenario_data_report, render_npv_cube_report,
)
from ingot.scenario_pricing.ibor_fixings import IborCurveBinding, sampled_curve_ibor_fixing

if TYPE_CHECKING:
    from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import MinimalSetupJointXvaRun


_ORE_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_NPV_ID = "Swap_20y"
_AGGREGATION_KEYS = (
    (0, "EUR-EONIA"),        # AggregationScenarioDataType::IndexFixing
    (0, "EUR-EURIBOR-6M"),   # AggregationScenarioDataType::IndexFixing
    (2, ""),                 # AggregationScenarioDataType::Numeraire
)
_SCENARIO_INDEX_TENORS = (
    "3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y",
)


def _required_text(node: ET.Element, path: str, expected: str) -> None:
    matches = node.findall(path)
    if len(matches) != 1 or (matches[0].text or "").strip() != expected:
        raise ValueError(f"MinimalSetup simulation source {path} differs from pinned ORE input")


def _scenario_generator_xml(source_simulation: bytes) -> str:
    root = ET.fromstring(source_simulation)
    parameters = root.find("./Parameters")
    if parameters is None:
        raise ValueError("MinimalSetup Simulation/Parameters is missing")
    for name, expected in (
        ("Grid", "81,6M"),
        ("Calendar", "EUR,GBP"),
        ("Sequence", "SobolBrownianBridge"),
        ("Seed", "42"),
        ("Samples", "1000"),
        ("Discretization", "Exact"),
    ):
        _required_text(parameters, f"./{name}", expected)
    if (parameters.find("./DayCounter") is not None
            or (parameters.findtext("./Ordering") or "Steps").strip() != "Steps"
            or (parameters.findtext("./DirectionIntegers") or "JoeKuoD7").strip() != "JoeKuoD7"):
        raise ValueError("MinimalSetup simulation clock or Sobol ordering differs")
    if any(child.tag not in {
        "Grid", "Calendar", "Sequence", "Scenario", "Seed", "Samples",
        "Discretization", "Ordering", "DirectionIntegers", "storeFlows",
        "storeCreditStateNPVs",
    } for child in parameters):
        raise ValueError("unsupported MinimalSetup simulation parameter")

    # ScenarioGeneratorData::toXML() serializes the resolved grid calendar,
    # default Actual/Actual ISDA clock, raw Grid token, sequence and defaults.
    calendar = ql.JointCalendar(ql.TARGET(), ql.UnitedKingdom(), ql.JoinHolidays).name()
    day_counter = ql.ActualActual(ql.ActualActual.ISDA).name()
    simulation = ET.Element("Simulation")
    params = ET.SubElement(simulation, "Parameters")
    for name, value in (
        ("Calendar", calendar),
        ("DayCounter", day_counter),
        ("Grid", "81,6M"),
        ("Sequence", "SobolBrownianBridge"),
        ("Seed", "42"),
        ("Samples", "1000"),
        ("Ordering", "Steps"),
        ("DirectionIntegers", "JoeKuoD7"),
        ("MporMode", "ActualDate"),
    ):
        ET.SubElement(params, name).text = value
    return ET.tostring(simulation, encoding="unicode", short_empty_elements=True)


def _cube_storage_options(source_simulation: bytes) -> tuple[bool, int]:
    """Resolve ORE's cube metadata from Simulation parameters and defaults."""
    root = ET.fromstring(source_simulation)
    parameters = root.find("./Parameters")
    if parameters is None:
        raise ValueError("MinimalSetup Simulation/Parameters is missing")

    flow_nodes = parameters.findall("./storeFlows")
    credit_nodes = parameters.findall("./storeCreditStateNPVs")
    if len(flow_nodes) > 1 or len(credit_nodes) > 1:
        raise ValueError("MinimalSetup cube storage parameters are duplicated")
    flow_value = (flow_nodes[0].text or "").strip() if flow_nodes else "N"
    if flow_value not in {"Y", "N"}:
        raise ValueError("unsupported MinimalSetup storeFlows setting")
    credit_value = (credit_nodes[0].text or "0").strip() if credit_nodes else "0"
    if not credit_value.isdigit():
        raise ValueError("MinimalSetup storeCreditStateNPVs must be a non-negative integer")
    return flow_value == "Y", int(credit_value)


def _source_simulation_bytes(source_file: Path, expected_sha256: str) -> bytes:
    """Read the exact resolved Setup file without requiring a staged input root."""
    path = Path(source_file)
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular resolved MinimalSetup simulation XML file is required")
    source_bytes = path.read_bytes()
    if sha256(source_bytes).hexdigest() != expected_sha256:
        raise ValueError("MinimalSetup calibrated paths and simulation XML differ")
    return source_bytes


def _scenario_index_curve_spec(source_simulation: bytes) -> tuple[ql.Period, ...]:
    """Resolve the pinned ScenarioSimMarket index-curve interpolation recipe."""
    root = ET.fromstring(source_simulation)
    market = root.find("./Market")
    if market is None:
        raise ValueError("MinimalSetup simulation Market block is missing")
    index_block = market.find("./Indices")
    indices = (() if index_block is None else tuple(
        (node.text or "").strip() for node in index_block
    ))
    yield_curves = market.find("./YieldCurves")
    curves = () if yield_curves is None else tuple(yield_curves)
    if (index_block is None or any(node.tag != "Index" for node in index_block)
            or len(indices) != 3 or indices != (
                "EUR-EURIBOR-6M", "EUR-EONIA", "GBP-LIBOR-6M")):
        raise ValueError("MinimalSetup ScenarioSimMarket index selection differs from source")
    if (yield_curves is None or len(curves) != 1 or curves[0].tag != "Configuration"
            or curves[0].attrib):
        raise ValueError("MinimalSetup ScenarioSimMarket requires one default yield-curve recipe")
    config = curves[0]
    if tuple(child.tag for child in config) != ("Tenors", "Interpolation", "Extrapolation"):
        raise ValueError("MinimalSetup ScenarioSimMarket yield-curve recipe has unsupported fields")
    tenor_tokens = tuple(part.strip().upper() for part in
                         (config.findtext("./Tenors") or "").split(",") if part.strip())
    if (tenor_tokens != _SCENARIO_INDEX_TENORS
            or (config.findtext("./Interpolation") or "").strip() != "LogLinear"
            or (config.findtext("./Extrapolation") or "").strip() != "Y"):
        raise ValueError(
            "MinimalSetup ScenarioSimMarket tenor/interpolation recipe differs from source")
    return tuple(ql.Period(token) for token in tenor_tokens)


def _index_fixings(
    run: MinimalSetupJointXvaRun,
    observation_dates: tuple[date, ...],
    source_simulation: bytes,
) -> dict[str, np.ndarray]:
    """Bind source indices to the pinned ORE ScenarioSimMarket projection."""
    from ingot.simulation.lgm import LGM1F

    asof = run.contract.asof
    tenor_periods = _scenario_index_curve_spec(source_simulation)
    model = LGM1F(run.calibration.eur_params)
    state = np.asarray(run.paths.eur_state, dtype=float)
    if state.shape != (len(observation_dates) + 1, len(run.paths.identity.path_ids)):
        raise ValueError("MinimalSetup EUR path dimensions differ from the source grid")
    bindings = (
        IborCurveBinding("EUR-EONIA", ql.Eonia(), run.actual.discount.source),
        IborCurveBinding("EUR-EURIBOR-6M", ql.Euribor6M(), run.actual.projection.source),
    )
    for binding in bindings:
        curve = binding.forwarding_curve
        if curve.reference_date != asof or curve.day_counter != "ACT/360":
            raise ValueError(
                f"MinimalSetup {binding.name} requires its source ACT/360 forwarding curve"
            )
    # The pinned CrossAssetModelScenarioGenerator floors emitted curve nodes at 1e-5.
    values: dict[str, np.ndarray] = {}
    for binding in bindings:
        values[binding.name] = np.vstack([
            sampled_curve_ibor_fixing(
                model, binding, asof=asof, observation_date=day,
                state_paths=state[row + 1], tenor_periods=tenor_periods,
                curve_day_counter=ql.Actual360(), minimum_discount_factor=1e-5)
            for row, day in enumerate(observation_dates)
        ])
        values[binding.name].setflags(write=False)
    return values


def render_minimal_setup_simulation_artifacts(
    run: MinimalSetupJointXvaRun, source_simulation_file: Path,
) -> tuple[bytes, bytes]:
    """Return ORE-format cube and aggregation-data gzip payloads.

    The NPV cube is float-backed, has an as-of row plus sparse future rows, and
    stores once-numeraire-deflated EUR marks, matching ORE's rawcube report.
    Aggregation data is double-backed and dense, contains only future
    valuation dates, and stores zero-based samples.
    """
    source_bytes = _source_simulation_bytes(
        source_simulation_file, run.paths.source_simulation_sha256)
    root_element = ET.fromstring(source_bytes)
    market = root_element.find("./Market")
    if market is None:
        raise ValueError("MinimalSetup simulation Market block is missing")
    currencies = tuple((node.text or "").strip()
                       for node in market.findall("./AggregationScenarioDataCurrencies/Currency"))
    indices = tuple((node.text or "").strip()
                    for node in market.findall("./AggregationScenarioDataIndices/Index"))
    if currencies != ("EUR",) or indices != ("EUR-EURIBOR-6M", "EUR-EONIA"):
        raise ValueError("MinimalSetup aggregation currencies or named indices differ from source")
    path_dates = tuple(run.paths.grid.calendar_dates)
    dates = tuple(run.paths.grid.calendar_dates[1:])
    path_ids = tuple(run.paths.identity.path_ids)
    if (len(dates) != 81 or len(path_ids) != 1000 or path_ids != tuple(range(1000))
            or run.contract.trade_id != _NPV_ID or path_dates[0] != run.contract.asof):
        raise ValueError("MinimalSetup ORE artifacts require the calibrated 81 x 1,000 source run")
    raw_marks = np.asarray(run.raw_marks_eur, dtype=float)
    numeraires = np.asarray(run.numeraires_eur, dtype=float)
    expected_shape = (len(path_dates), len(path_ids))
    if (raw_marks.shape != expected_shape or numeraires.shape != expected_shape
            or not np.isfinite(raw_marks).all() or not np.isfinite(numeraires).all()
            or np.any(numeraires <= 0) or not np.all(numeraires[0] == 1.0)
            or not np.all(raw_marks[0] == run.contract.npv)):
        raise ValueError("MinimalSetup source marks or numeraires have invalid shape, values, or t0")
    fixing_values = _index_fixings(run, dates, source_bytes)
    source_hashes = dict(run.source_input_sha256)
    expected_fixings = {"EUR-EONIA", "EUR-EURIBOR-6M"}
    if (set(fixing_values) != expected_fixings or not source_hashes.get("simulation.xml")
            or any(fixing_values[name].shape != (len(dates), len(path_ids))
                   for name in expected_fixings)):
        raise ValueError("MinimalSetup aggregation keys or fixing arrays differ from source")
    future_numeraires = numeraires[1:]
    if (future_numeraires.shape != (len(dates), len(path_ids))
            or not np.isfinite(future_numeraires).all() or np.any(future_numeraires <= 0)):
        raise ValueError("MinimalSetup aggregation numeraire dimensions or values are invalid")
    scenario_xml = _scenario_generator_xml(source_bytes)
    store_flows, store_credit_state_npvs = _cube_storage_options(source_bytes)
    cube_values = NpvCubeReportValues(
        run.contract.asof, run.contract.trade_id, run.contract.npv, dates, path_ids,
        tuple(tuple(float(value) for value in row) for row in raw_marks),
        tuple(tuple(float(value) for value in row) for row in numeraires),
        scenario_xml, store_flows, store_credit_state_npvs)
    cube = render_npv_cube_report(cube_values)
    aggregation_values = AggregationScenarioReportValues(
        dates, path_ids, _AGGREGATION_KEYS,
        tuple((name, tuple(tuple(float(value) for value in row) for row in matrix))
              for name, matrix in (
                  ("EUR-EONIA", fixing_values["EUR-EONIA"]),
                  ("EUR-EURIBOR-6M", fixing_values["EUR-EURIBOR-6M"]),
                  ("", future_numeraires),
              )))
    scenario_data = render_aggregation_scenario_data_report(aggregation_values)
    return cube, scenario_data


__all__ = ["render_minimal_setup_simulation_artifacts"]
