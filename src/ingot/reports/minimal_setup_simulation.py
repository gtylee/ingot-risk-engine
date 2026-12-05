"""Pinned ORE-format simulation intermediates for MinimalSetup diagnostics.

Serialization conventions follow ORE commit bf423b2b: cube_io.cpp,
aggregationscenariodata.hpp, scenariogeneratordata.cpp, and
amcvaluationengine.cpp. These files are generated from the typed calibrated
path run; their presence does not establish native numerical acceptance.
"""
from __future__ import annotations

import gzip
import math
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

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


def _render_npv_cube(run: MinimalSetupJointXvaRun, scenario_xml: str, *,
                     store_flows: bool, store_credit_state_npvs: int) -> bytes:
    dates = run.paths.grid.calendar_dates
    observations = dates[1:]
    path_ids = run.paths.identity.path_ids
    if (not observations or len(observations) != 81 or len(path_ids) != 1000
            or path_ids != tuple(range(1000)) or run.contract.trade_id != _NPV_ID
            or dates[0] != run.contract.asof
            or not np.all(run.raw_marks_eur[0] == run.contract.npv)):
        raise ValueError("MinimalSetup ORE cube requires the calibrated source 81 x 1,000 path run")

    raw_marks = np.asarray(run.raw_marks_eur, dtype=float)
    numeraires = np.asarray(run.numeraires_eur, dtype=float)
    expected_shape = (len(dates), len(path_ids))
    if (raw_marks.shape != expected_shape or numeraires.shape != expected_shape
            or not np.isfinite(raw_marks).all() or not np.isfinite(numeraires).all()
            or np.any(numeraires <= 0) or not np.all(numeraires[0] == 1.0)):
        raise ValueError("MinimalSetup source marks or numeraires have invalid shape, values, or t0")
    # NPVCalculator::npv applies fx/numeraire before storing into the common
    # NPVCube. ORE's rawcube report and saveCube both serialize those same
    # once-deflated cube values; only storage precision differs.
    deflated_marks = raw_marks / numeraires
    marks = np.asarray(deflated_marks, dtype=np.float32)
    if not np.isfinite(marks).all() or store_credit_state_npvs < 0:
        raise ValueError("MinimalSetup source cube values or storage metadata are invalid")
    lines = [
        f"# asof       : {dates[0].isoformat()}",
        "# numIds     : 1",
        f"# numDates   : {len(observations)}",
        "# samples    : 1000",
        "# depth      : 1",
        "# usesDblPrc : false",
        "# dates      : ",
        *(f"# {day.isoformat()}" for day in observations),
        "# ids        : ",
        f"# {_NPV_ID}",
        f"# scenGenDta : {scenario_xml}",
        f"# storeFlows : {str(store_flows).lower()}",
        f"# storeCrSt  : {store_credit_state_npvs}",
        "#id,date,sample,depth,value",
        # NPVCube stores t0 separately as a double and serializes it through
        # the same nine-significant-digit stream as this float-backed cube.
        f"0,0,0,0,{format(float(deflated_marks[0, 0]), '.9g')}",
    ]
    # cube_io.cpp stores float-backed NPVCube values with max_digits10 and
    # omits exactly-zero future marks. Its date index is one-based and sample
    # index remains zero-based in this internal format.
    for date_index in range(len(observations)):
        for sample_index in range(len(path_ids)):
            value = float(marks[date_index + 1, sample_index])
            if value != 0.0:
                lines.append(
                    f"0,{date_index + 1},{sample_index},0,{format(value, '.9g')}"
                )
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


def _render_aggregation_scenario_data(
    run: MinimalSetupJointXvaRun,
    observation_dates: tuple[date, ...],
    fixing_values: dict[str, np.ndarray],
) -> bytes:
    path_ids = run.paths.identity.path_ids
    if (len(observation_dates) != 81 or len(path_ids) != 1000
            or path_ids != tuple(range(1000))):
        raise ValueError("MinimalSetup aggregation data requires 81 dates and 1,000 samples")
    source_hashes = dict(run.source_input_sha256)
    # ORE drops EUR from FXSpot because it is the domestic simulation currency.
    if (set(fixing_values) != {"EUR-EONIA", "EUR-EURIBOR-6M"}
            or not source_hashes.get("simulation.xml")):
        raise ValueError("MinimalSetup aggregation keys differ from source Simulation/Market")
    if (fixing_values["EUR-EONIA"].shape != (81, 1000)
            or fixing_values["EUR-EURIBOR-6M"].shape != (81, 1000)):
        raise ValueError("MinimalSetup aggregation fixing arrays have incorrect dimensions")

    numeraires = np.asarray(run.numeraires_eur[1:], dtype=float)
    if numeraires.shape != (81, 1000) or not np.isfinite(numeraires).all() or np.any(numeraires <= 0):
        raise ValueError("MinimalSetup aggregation numeraire dimensions or values are invalid")
    values = {
        "EUR-EONIA": fixing_values["EUR-EONIA"],
        "EUR-EURIBOR-6M": fixing_values["EUR-EURIBOR-6M"],
        "": numeraires,
    }
    lines = [
        "# dimDates   : 81",
        "# dimSamples : 1000",
        f"# keys       : {len(_AGGREGATION_KEYS)}",
        *(f"# {kind},{qualifier}" for kind, qualifier in _AGGREGATION_KEYS),
        "#date,sample,key,value",
    ]
    for date_index in range(81):
        for sample_index in range(1000):
            for key_index, (_, qualifier) in enumerate(_AGGREGATION_KEYS):
                value = float(values[qualifier][date_index, sample_index])
                if not math.isfinite(value):
                    raise ValueError("MinimalSetup aggregation data contains a nonfinite value")
                lines.append(
                    f"{date_index + 1},{sample_index},{key_index},{format(value, '.17g')}"
                )
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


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
    dates = tuple(run.paths.grid.calendar_dates[1:])
    fixing_values = _index_fixings(run, dates)
    scenario_xml = _scenario_generator_xml(source_bytes)
    store_flows, store_credit_state_npvs = _cube_storage_options(source_bytes)
    cube = _render_npv_cube(
        run, scenario_xml, store_flows=store_flows,
        store_credit_state_npvs=store_credit_state_npvs)
    scenario_data = _render_aggregation_scenario_data(run, dates, fixing_values)
    return cube, scenario_data


__all__ = ["render_minimal_setup_simulation_artifacts"]
