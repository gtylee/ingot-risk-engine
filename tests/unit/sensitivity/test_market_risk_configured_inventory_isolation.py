"""Configured inventory is isolated from caller QuantLib histories."""
from __future__ import annotations

from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.market_risk_configured_inventory import (
    render_configured_factor_inventory,
)
from ingot.adapters.risk_inputs.market_risk_equity_spot_inventory import (
    build_configured_equity_spot_inventory,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import (
    LinearZeroPolicy, ORESensitivityCurveSelection,
)
from ingot.market_builders.future_helper import _exact_history
from ingot.sensitivity.types import UnsupportedSensitivityError
from tests.fixtures.test_source_roots import NATIVE_ROOT


_SOURCE = NATIVE_ROOT / "Examples/MarketRisk/Input/ore_sensi.xml"


def _stage_case(tmp_path: Path, name: str) -> Path:
    if not _SOURCE.is_file():
        pytest.skip("pinned native MarketRisk source is unavailable")
    examples = NATIVE_ROOT / "Examples"
    root = tmp_path / name / "Examples"
    (root / "MarketRisk").mkdir(parents=True)
    shutil.copytree(examples / "MarketRisk/Input", root / "MarketRisk/Input")
    shutil.copytree(examples / "Input", root / "Input")
    return root / "MarketRisk/Input/ore_sensi.xml"


def _history_snapshot(manager, indices):
    return (
        tuple(manager.histories()),
        tuple((index.name(), tuple((day.ISO(), value)
                                   for day, value in zip(index.timeSeries().dates(),
                                                         index.timeSeries().values())))
              for index in indices),
    )


def test_configured_inventory_worker_preserves_all_caller_histories_on_success_and_failure(tmp_path):
    source = _stage_case(tmp_path, "success")
    failing = _stage_case(tmp_path, "failure")
    simulation = failing.parent / "simulation.xml"
    tree = ET.parse(simulation)
    node = tree.getroot().find("./Market/CapFloorVolatilities/AdjustOptionletPillars")
    if node is None:
        parent = tree.getroot().find("./Market/CapFloorVolatilities")
        assert parent is not None
        node = ET.SubElement(parent, "AdjustOptionletPillars")
    node.text = "true"
    tree.write(simulation, encoding="utf-8", xml_declaration=True)

    manager = ql.IndexManager.instance()
    affected = ql.Euribor3M()
    unrelated = ql.Euribor6M()
    fixing_day = ql.Date(5, 2, 2016)
    with ExitStack() as stack:
        stack.enter_context(_exact_history(affected, {fixing_day: 0.0123}))
        stack.enter_context(_exact_history(unrelated, {fixing_day: 0.0456}))
        before = _history_snapshot(manager, (affected, unrelated))

        report = render_configured_factor_inventory(
            source, allow_separate_sensitivity_engine=True, require_selected_sources=True)
        assert len(report.splitlines()) - 1 == 436
        assert _history_snapshot(manager, (affected, unrelated)) == before

        with pytest.raises(UnsupportedSensitivityError, match="worker failed"):
            render_configured_factor_inventory(
                failing, allow_separate_sensitivity_engine=True, require_selected_sources=True)
        assert _history_snapshot(manager, (affected, unrelated)) == before


def test_selected_missing_equity_source_defers_configured_inventory(tmp_path):
    source = _stage_case(tmp_path, "equity-missing")
    baseline = build_configured_equity_spot_inventory(source)
    assert baseline.unresolved_selected_factors == ()
    assert "EquitySpot/SPXE" in baseline.omitted_factors

    curve_config = source.parent.parent.parent / "Input/curveconfig.xml"
    tree = ET.parse(curve_config)
    rows = tree.getroot().findall("./EquityCurves/EquityCurve")
    ftse = [row for row in rows if row.findtext("CurveId") == "FTSE"]
    assert len(ftse) == 1, "expected one selected FTSE equity curve"
    tree.getroot().find("./EquityCurves").remove(ftse[0])
    tree.write(curve_config, encoding="utf-8", xml_declaration=True)

    inventory = build_configured_equity_spot_inventory(source)
    assert "EquitySpot/FTSE" in inventory.unresolved_selected_factors
    assert "EquitySpot/SPXE" not in inventory.unresolved_selected_factors
    with pytest.raises(UnsupportedSensitivityError, match="EquitySpot/FTSE"):
        render_configured_factor_inventory(
            source, allow_separate_sensitivity_engine=True, require_selected_sources=True)


def test_configured_inventory_worker_launch_is_bound_to_imported_package(monkeypatch, tmp_path):
    module = import_module("ingot.adapters.report_inputs.market_risk_configured_inventory")
    package_root = Path(module.__file__).resolve().parents[3]
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout="header\nrow\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = module.render_configured_factor_inventory(tmp_path / "request.xml")
    assert result == "header\nrow\n"
    assert seen["command"][0] == sys.executable
    assert seen["command"][1:3] == ["-P", "-c"]
    assert seen["command"][3] == module._WORKER_BOOTSTRAP
    assert str(package_root) not in module._WORKER_BOOTSTRAP
    assert seen["command"][4] == str(package_root)
    assert seen["command"][-2] == str(package_root)
    assert seen["command"][-1] == ""
    assert "cwd" not in seen
    assert "env" not in seen

    selection = ORESensitivityCurveSelection(
        "a" * 64, "LinearZero", "FlatFwd", LinearZeroPolicy.RATES_ONLY_GRID_BOUNDED)
    module.render_configured_factor_inventory(
        tmp_path / "request.xml", curve_selection=selection)
    assert seen["command"][-1] == "a" * 64 + "|LinearZero|FlatFwd|rates-only-grid-bounded"


def test_inventory_worker_refuses_a_different_package_origin(capsys, tmp_path):
    worker = import_module(
        "ingot.adapters.report_inputs.market_risk_configured_inventory_worker")
    result = worker.main([str(tmp_path / "request.xml"), "0", "0", str(tmp_path), ""])
    assert result == 3
    assert "origin does not match" in capsys.readouterr().err
