"""Pinned ORE-format simulation intermediates for MinimalSetup diagnostics.

Serialization conventions follow ORE commit bf423b2b: cube_io.cpp,
aggregationscenariodata.hpp, scenariogeneratordata.cpp, and
amcvaluationengine.cpp. These files are generated from the typed calibrated
path run; their presence does not establish native numerical acceptance.
"""
from __future__ import annotations

import math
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

if TYPE_CHECKING:
    from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import MinimalSetupJointXvaRun


_ORE_SOURCE_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_NPV_ID = "Swap_20y"
_AGGREGATION_KEYS = (
    (0, "EUR-EONIA"),        # AggregationScenarioDataType::IndexFixing
    (0, "EUR-EURIBOR-6M"),   # AggregationScenarioDataType::IndexFixing
    (2, ""),                 # AggregationScenarioDataType::Numeraire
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


def _index_fixings(run: MinimalSetupJointXvaRun, observation_dates: tuple[date, ...]
                   ) -> dict[str, np.ndarray]:
    """Apply ORE's LgmImpliedYtsFwdFwdCorrected fixing calculation.

    The curve reference time is the EUR source ACT/360 date clock. The LGM
    state comes from the source Actual/Actual process path. The initial curve
    ratio and Gaussian correction are exactly the native forward-corrected
    implied-curve identity; no expected or previously written output is read.
    """
    from ingot.simulation.lgm import LGM1F

    asof = run.contract.asof
    model = LGM1F(run.calibration.eur_params)
    state = np.asarray(run.paths.eur_state, dtype=float)
    if state.shape != (len(observation_dates) + 1, len(run.paths.identity.path_ids)):
        raise ValueError("MinimalSetup EUR path dimensions differ from the source grid")

    curves = {
        "EUR-EONIA": (ql.Eonia(), run.actual.discount.source),
        "EUR-EURIBOR-6M": (ql.Euribor6M(), run.actual.projection.source),
    }
    result: dict[str, np.ndarray] = {}
    for name, (index, curve) in curves.items():
        if curve.reference_date != asof or curve.day_counter != "ACT/360":
            raise ValueError(f"MinimalSetup {name} requires its source ACT/360 forwarding curve")
        values = np.empty((len(observation_dates), len(run.paths.identity.path_ids)), dtype=float)
        for date_index, day in enumerate(observation_dates):
            qday = ql.Date(day.day, day.month, day.year)
            fixing_date = index.fixingCalendar().adjust(qday, ql.Following)
            value_date = index.valueDate(fixing_date)
            maturity_date = index.maturityDate(value_date)
            value_day = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
            maturity_day = date(maturity_date.year(), maturity_date.month(), maturity_date.dayOfMonth())
            tau = float(index.dayCounter().yearFraction(value_date, maturity_date))
            if (value_day < day or maturity_day <= value_day or not math.isfinite(tau) or tau <= 0):
                raise ValueError(f"MinimalSetup {name} fixing period is invalid at {day}")
            curve_time = float(curve.time_from_date(day))
            value_time = float(curve.time_from_date(value_day))
            maturity_time = float(curve.time_from_date(maturity_day))
            if value_time < curve_time or maturity_time <= value_time:
                raise ValueError(f"MinimalSetup {name} fixing dates precede the scenario curve")
            value_bond = model.conditional_bond(
                curve_time, value_time, state[date_index + 1], curve)
            maturity_bond = model.conditional_bond(
                curve_time, maturity_time, state[date_index + 1], curve)
            rates = (np.asarray(value_bond, dtype=float)
                     / np.asarray(maturity_bond, dtype=float) - 1.0) / tau
            if not np.isfinite(rates).all():
                raise ArithmeticError(f"MinimalSetup {name} fixing is nonfinite at {day}")
            values[date_index] = rates
        values.setflags(write=False)
        result[name] = values
    return result


def render_minimal_setup_simulation_artifacts(
    run: MinimalSetupJointXvaRun, source_input: Path,
) -> tuple[bytes, bytes]:
    """Return ORE-format cube and aggregation-data gzip payloads.

    The NPV cube is float-backed, has an as-of row plus sparse future rows, and
    stores once-numeraire-deflated EUR marks, matching ORE's rawcube report.
    Aggregation data is double-backed and dense, contains only future
    valuation dates, and stores zero-based samples.
    """
    root = Path(source_input)
    simulation = root / "simulation.xml"
    if simulation.is_symlink() or not simulation.is_file():
        raise ValueError("regular MinimalSetup simulation.xml source is required")
    source_bytes = simulation.read_bytes()
    if run.paths.source_simulation_sha256 != sha256(source_bytes).hexdigest():
        raise ValueError("MinimalSetup calibrated paths and simulation XML differ")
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
    fixing_values = _index_fixings(run, dates)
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
