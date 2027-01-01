"""Ordinary forward-starting swap calendars match isolated ORE semantics."""
from pathlib import Path
import csv
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot import engine
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker


def _case(tmp_path):
    raw = Path(__file__).resolve().parents[1] / "fixtures" / "minimal_eur_swap" / "Input"
    shutil.copytree(raw, tmp_path / "Input")
    return tmp_path / "Input" / "ore.xml"


def _declare_calendar(ore_xml):
    tree = ET.parse(ore_xml)
    ET.SubElement(tree.find("Setup"), "Parameter", name="calendarAdjustment").text = "calendar.xml"
    tree.write(ore_xml, encoding="utf-8", xml_declaration=True)
    return ore_xml.with_name("calendar.xml")


def _write_calendar(path, *, holiday=True):
    dates = "<Date>2016-09-01</Date>" if holiday else ""
    path.write_text(f"<CalendarAdjustments><Calendar name='TARGET'><AdditionalHolidays>{dates}"
                    "</AdditionalHolidays><AdditionalBusinessDays/></Calendar></CalendarAdjustments>")


def _reports(ore_xml):
    case = ore_xml.parent.parent
    completed = subprocess.run([sys.executable, "-m", "ingot", "Input/ore.xml"],
                               cwd=case, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return tuple((case / "Output" / file).read_bytes() for file in ("npv.csv", "flows.csv"))


def _rows(data):
    return list(csv.DictReader(data.decode().removeprefix("#").splitlines()))


def test_generic_ordinary_calendar_matches_pinned_native_moved_coupon(tmp_path):
    ore_xml = _case(tmp_path)
    unadjusted = _reports(ore_xml)
    calendar = _declare_calendar(ore_xml)
    target, date = ql.TARGET(), ql.Date(1, 9, 2016)
    assert target.isBusinessDay(date)
    adjusted = []
    for holiday in (True, False, True):
        _write_calendar(calendar, holiday=holiday)
        adjusted.append(_reports(ore_xml))
        assert target.isBusinessDay(date)
    assert adjusted[0] == adjusted[2]
    assert adjusted[1] == unadjusted

    # Independently executed pinned ORE bf423b2b using this public fixture and directive.
    assert float(_rows(adjusted[0][0])[0]["NPV"]) == pytest.approx(1335.206507, abs=5e-7, rel=0)
    flows = _rows(adjusted[0][1])
    assert len(flows) == 60
    moved = next(row for row in flows if (row["LegNo"], row["CashflowNo"]) == ("1", "1"))
    assert (moved["PayDate"], moved["AccrualEndDate"]) == ("2016-09-02", "2016-09-02")


def test_generic_calendar_auto_refuses_effective_in_process(tmp_path):
    ore_xml = _case(tmp_path)
    _write_calendar(_declare_calendar(ore_xml))
    with pytest.raises(ValueError, match="requires the isolated ordinary CLI"):
        engine.run_ordinary_pricing(ore_xml)
    assert not (tmp_path / "Output").exists()


@pytest.mark.parametrize("change_source", (False, True))
def test_generic_calendar_failure_restores_parent_and_prior_reports(tmp_path, monkeypatch, change_source):
    ore_xml = _case(tmp_path)
    old = _reports(ore_xml)
    calendar = _declare_calendar(ore_xml)
    _write_calendar(calendar)
    target, date = ql.TARGET(), ql.Date(1, 9, 2016)
    original_evaluate = engine.evaluate_cashflows

    def evaluate(*args, **kwargs):
        assert not target.isBusinessDay(date)
        if not change_source:
            raise RuntimeError("injected evaluation failure")
        result = original_evaluate(*args, **kwargs)
        _write_calendar(calendar, holiday=False)
        return result

    monkeypatch.setattr(engine, "evaluate_cashflows", evaluate)
    diagnostic = "source changed" if change_source else "injected evaluation failure"
    with _isolated_cli_calendar_worker(), pytest.raises((RuntimeError, ValueError), match=diagnostic):
        engine.run_ordinary_pricing(ore_xml)
    assert target.isBusinessDay(date)
    assert old == tuple((tmp_path / "Output" / p).read_bytes() for p in ("npv.csv", "flows.csv"))


def test_split_launch_selects_ordinary_portfolio_calendar_and_output(tmp_path):
    launch = tmp_path / "launch"
    xml = _case(launch)
    calendar = _declare_calendar(xml)
    _write_calendar(calendar)
    config_dir = tmp_path / "config"
    shutil.copytree(xml.parent, config_dir / "Input")
    config = config_dir / "ore.xml"
    xml.rename(config)
    decoy_calendar = config_dir / "Input" / calendar.name
    _write_calendar(decoy_calendar, holiday=False)
    portfolio = config_dir / "Input/portfolio_swap.xml"
    decoy = ET.parse(portfolio)
    for node in decoy.findall(".//Notional"):
        node.text = str(float(node.text) * 2)
    decoy.write(portfolio)
    decoy_out = config_dir / "Output"
    decoy_out.mkdir()
    (decoy_out / "npv.csv").write_text("wrong output tree")
    command = (sys.executable, "-m", "ingot", str(config))
    run = subprocess.run(command, cwd=launch, text=True, capture_output=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    real = launch / "Output"
    npv = (real / "npv.csv").read_bytes()
    assert float(_rows(npv)[0]["NPV"]) == pytest.approx(1335.206507, abs=5e-7, rel=0)
    rows = _rows((real / "flows.csv").read_bytes())
    assert any(row["LegNo"] == "1" and row["CashflowNo"] == "1"
               and row["PayDate"] == "2016-09-02" for row in rows)
    assert (decoy_out / "npv.csv").read_text() == "wrong output tree"
    before = {path.name: path.read_bytes() for path in real.iterdir() if path.is_file()}
    for intended in (launch / "Input/portfolio_swap.xml", calendar):
        data = intended.read_bytes()
        intended.unlink()
        result = subprocess.run(command, cwd=launch, text=True, capture_output=True, timeout=60)
        assert result.returncode == 255, result.stdout + result.stderr
        assert before == {path.name: path.read_bytes() for path in real.iterdir() if path.is_file()}
        intended.write_bytes(data)


def test_calendar_launcher_defers_engine_imports_to_worker(tmp_path):
    xml = _case(tmp_path)
    _write_calendar(_declare_calendar(xml))
    # Stop at the worker boundary. The end-to-end case above runs the worker.
    probe = """
import subprocess, sys
from types import SimpleNamespace
from ingot.cli import main
def launch(cmd, **kw):
    assert cmd[1:3] == ["-m", "ingot._calendar_worker"]
    assert "ingot.engine" not in sys.modules
    assert "ingot.cli_calibration" not in sys.modules
    assert "ingot.adapters.report_inputs.curvebuilding_candidates" not in sys.modules
    return SimpleNamespace(returncode=77)
subprocess.run = launch
assert main() == 77
"""
    subprocess.run([sys.executable, "-c", probe, str(xml)], cwd=tmp_path, check=True)
