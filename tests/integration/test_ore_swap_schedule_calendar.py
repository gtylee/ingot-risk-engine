"""The swap XML schedule uses native ORE spellings for US calendars."""

import csv
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main
from ingot.conventions.calendars import resolve_calendar
from ingot.engine import run
from ingot.errors import UnsupportedInputError


def test_ore_swap_schedule_us_holiday_and_atomic_refusal(tmp_path, capsys, monkeypatch):
    fixture = Path(__file__).parents[1] / "fixtures/minimal_eur_swap/Input"
    input_dir = tmp_path / "Input"
    shutil.copytree(fixture, input_dir)
    entrypoint = input_dir / "ore.xml"
    portfolio = input_dir / "portfolio_swap.xml"
    output_dir = tmp_path / "Output"
    # The public CLI resolves relative Setup paths from launch cwd.
    monkeypatch.chdir(tmp_path)
    tree = ET.parse(portfolio)
    rules = tree.findall("./Trade/SwapData/LegData/ScheduleData/Rules")
    assert len(rules) == 2
    for rule in rules:
        rule.find("StartDate").text = "20160704"
        rule.find("EndDate").text = "20170704"

    def set_calendar(name):
        for rule in rules:
            rule.find("Calendar").text = name
        tree.write(portfolio, encoding="utf-8", xml_declaration=True)

    def payment_dates():
        with (output_dir / "flows.csv").open(newline="") as stream:
            return {row["PayDate"] for row in csv.DictReader(stream)}

    set_calendar("TARGET")
    run(entrypoint)
    assert "2017-07-04" in payment_dates()
    for calendar in ("US", "US-SET", "JoinHolidays(TARGET,US)"):
        set_calendar(calendar)
        assert main([str(entrypoint)]) == 0
        assert "2017-07-05" in payment_dates()
        assert "2017-07-04" not in payment_dates()
    before = {path.name: path.read_bytes() for path in output_dir.iterdir()}
    assert {"npv.csv", "flows.csv", "log.txt"} <= before.keys()

    for calendar in ("UnitedStates", "us-set", "JoinHolidays(TARGET,UnitedStates)"):
        set_calendar(calendar)
        assert main([str(entrypoint)]) == 255
        assert f"ScheduleData/Rules/Calendar {calendar!r}" in capsys.readouterr().out
        assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before
        with pytest.raises(UnsupportedInputError, match="ScheduleData/Rules/Calendar"):
            run(entrypoint)
        assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before
    # Python convenience calendar aliases outside the strict XML boundary
    # retain their original behaviour.
    assert resolve_calendar("UnitedStates").name() == resolve_calendar("US").name()
    assert resolve_calendar("us-set").name() == resolve_calendar("US-SET").name()
