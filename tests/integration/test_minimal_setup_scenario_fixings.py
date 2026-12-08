"""Pinned ORE ScenarioSimMarket index-curve fixing regression."""
from __future__ import annotations

from tests.fixtures.test_source_roots import NATIVE_OUTPUT_ROOT, NATIVE_ROOT, PYTHONORE_ROOT

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.minimal_setup_simulation import _scenario_index_curve_spec
from ingot.adapters.report_inputs.minimal_setup_simulation import _ORE_SOURCE_COMMIT


_ROOT = Path(__file__).resolve().parents[2]
_PIN = json.loads((_ROOT / "tests/oracle_records/minimal_setup_scenario_fixings.json")
                  .read_text())
_ENGINE_INPUT = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
_PYTHONORE_INPUT = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'
_NATIVE_REPORT = NATIVE_OUTPUT_ROOT / "minimalsetup/Examples/MinimalSetup/Output/scenariodata.csv.gz"
_HAS_PINNED_INPUTS = _ENGINE_INPUT.is_dir() and _PYTHONORE_INPUT.is_dir()


def _simulation_xml() -> bytes:
    return b"""<Simulation><Market>
      <YieldCurves><Configuration>
        <Tenors>3M,6M,1Y,2Y,3Y,4Y,5Y,7Y,10Y,12Y,15Y,20Y</Tenors>
        <Interpolation>LogLinear</Interpolation><Extrapolation>Y</Extrapolation>
      </Configuration></YieldCurves>
      <Indices><Index>EUR-EURIBOR-6M</Index><Index>EUR-EONIA</Index>
        <Index>GBP-LIBOR-6M</Index></Indices>
    </Market></Simulation>"""


def test_source_recipe_resolves_and_rejects_curve_or_index_mutations():
    source = _simulation_xml()
    periods = _scenario_index_curve_spec(source)
    assert tuple((period.length(), period.units()) for period in periods) == (
        (3, ql.Months), (6, ql.Months), (1, ql.Years), (2, ql.Years),
        (3, ql.Years), (4, ql.Years), (5, ql.Years), (7, ql.Years),
        (10, ql.Years), (12, ql.Years), (15, ql.Years), (20, ql.Years),
    )
    for changed in (
        source.replace(b"LogLinear", b"LinearZero"),
        source.replace(b"Extrapolation>Y", b"Extrapolation>N"),
        source.replace(b"3M,6M,1Y", b"1M,6M,1Y"),
        source.replace(b"EUR-EONIA", b"EUR-ESTR"),
        source.replace(b"</YieldCurves>", b"<Configuration /></YieldCurves>"),
        source.replace(b"</Indices>", b"<Unexpected>extra</Unexpected></Indices>"),
        source.replace(b"</Configuration>", b"<Tenors>1M</Tenors></Configuration>"),
    ):
        with pytest.raises(ValueError):
            _scenario_index_curve_spec(changed)


@pytest.mark.skipif(
    not _HAS_PINNED_INPUTS, reason="pinned MinimalSetup source trees are unavailable")
def test_pinned_native_scenario_fixings_and_numeraire():
    from ingot.adapters.report_inputs.minimal_setup_simulation import _index_fixings
    from ingot.adapters.scenario_inputs.minimal_setup_joint_xva import (
        run_minimal_setup_joint_xva,
    )

    source = (_ENGINE_INPUT / "simulation.xml").read_bytes()
    assert _PIN["engine_commit"] == _ORE_SOURCE_COMMIT
    assert sha256(source).hexdigest() == _PIN["simulation_sha256"]
    if _NATIVE_REPORT.is_file():
        assert sha256(_NATIVE_REPORT.read_bytes()).hexdigest() == (
            _PIN["native_scenariodata_sha256"])
    run = run_minimal_setup_joint_xva(
        _ENGINE_INPUT, _PYTHONORE_INPUT, path_count=_PIN["path_count"],
        run_id="pinned-scenario-fixing-regression",
    )
    assert run.observation_dates[60] == date(2046, 8, 6)
    values = _index_fixings(run, run.observation_dates, source)
    selected = _PIN["selected_rows"]
    for name in ("EUR-EONIA", "EUR-EURIBOR-6M"):
        assert abs(float(values[name][0, 0]) - selected["date_1_sample_0"][name]) <= 1e-8
        assert abs(float(values[name][60, 596]) - selected["date_61_sample_596"][name]) <= 1e-8
        assert abs(float(values[name][0].mean()) - _PIN["date_1_means"][name]) <= 1e-8

    numeraires = run.numeraires_eur
    assert abs(float(numeraires[1, 0]) - selected["date_1_sample_0"]["numeraire"]) <= 1e-8
    assert abs(float(numeraires[61, 596]) - selected["date_61_sample_596"]["numeraire"]) <= 1e-8
    assert abs(float(numeraires[1].mean()) - _PIN["date_1_means"]["numeraire"]) <= 1e-8
