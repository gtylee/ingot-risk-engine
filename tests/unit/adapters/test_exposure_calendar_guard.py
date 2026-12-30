"""Exposure calendar source refusal precedes any financial builder."""
from __future__ import annotations

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters import original_cli_reports as reports
from ingot.adapters.exposure_calendar_guard import preflight_exposure_calendars


def _adjust(*, holidays="", business="", name="TARGET"):
    return ("<CalendarAdjustments>"
            f"<Calendar name='{name}'><AdditionalHolidays>{holidays}</AdditionalHolidays>"
            f"<AdditionalBusinessDays>{business}</AdditionalBusinessDays>"
            "</Calendar></CalendarAdjustments>")


def _case(tmp_path, data=None, *, configured=True):
    source = tmp_path / "Input" / "ore.xml"
    source.parent.mkdir(exist_ok=True)
    entry = '<Parameter name="calendarAdjustment">adjustments.xml</Parameter>' if configured else ""
    source.write_text(
        f"<ORE><Setup>{entry}</Setup><Analytics><Analytic type='npv'>"
        "<Parameter name='active'>Y</Parameter><Parameter name='baseCurrency'>EUR</Parameter>"
        "</Analytic></Analytics></ORE>",
        encoding="utf-8",
    )
    if data is not None:
        source.with_name("adjustments.xml").write_text(data, encoding="utf-8")
    return source


_INERT = _adjust(holidays="<Date>2016-02-06</Date>", business="<Date>2016-02-08</Date>")
_HOLIDAY = _adjust(holidays="<Date>2016-02-08</Date>")
_BUSINESS = _adjust(business="<Date>2016-02-06</Date>")
_CUSTOM = _adjust().replace("<Calendar name='TARGET'>", "<Calendar name='New'><BaseCalendar>TARGET</BaseCalendar>")


@pytest.mark.parametrize(("data", "reason"), [
    (_HOLIDAY, "2016-02-08 as holiday"),
    (_BUSINESS, "2016-02-06 as business day"),
    (_CUSTOM, "BaseCalendar"),
    (_adjust(name="NeverACalendar"), "unsupported calendar"),
    (_adjust(name="target"), "unsupported calendar adjustment calendar 'target'"),
    (_adjust(name="Target"), "unsupported calendar adjustment calendar 'Target'"),
    (_adjust(name="TARGET "), "unsupported calendar adjustment calendar 'TARGET '"),
    (_adjust(name="USSET"), "unsupported calendar adjustment calendar 'USSET'"),
    (_adjust(name="JAPAN"), "unsupported calendar adjustment calendar 'JAPAN'"),
    (_adjust(name="WEEKENDSONLY"), "unsupported calendar adjustment calendar 'WEEKENDSONLY'"),
    (_adjust(name="AED"), "unsupported calendar adjustment calendar 'AED'"),
    (_adjust(name="target", holidays="<Date>2016-02-06</Date>"),
     "unsupported calendar adjustment calendar 'target'"),
    (_adjust(name="TARGET,USD"), "unsupported calendar"),
    (_adjust(holidays="<Date>20160206</Date>"), "YYYY-MM-DD"),
    (_adjust(business="<Date>2016-02-30</Date>"), "day is out of range"),
    (_adjust(holidays="<Date>2016-02-06</Date>", business="<Date>2016-02-06</Date>"), "nonconflicting"),
    (_INERT.replace("</Calendar>", "<AdditionalHolidays/></Calendar>"), "unsupported calendar adjustment field"),
    ("<CalendarAdjustments><garbage/></CalendarAdjustments>", "unsupported calendar adjustment declaration"),
    ("<CalendarAdjustments><Calendar", "unclosed token"),
    (None, "regular raw file"),
])
def test_unrepresented_calendar_does_not_dispatch_financial_builder(tmp_path, monkeypatch, data, reason):
    source = _case(tmp_path, data)

    def fail(*args, **kwargs):
        pytest.fail("financial builder ran before the Exposure calendar preflight")

    monkeypatch.setattr(reports, "_build_linear_lgm", fail)
    result = reports.build_original_cli_reports(source, "exposure_linear_lgm_original")
    assert reason in result.error
    assert not result.reports and not result.artifacts
    assert result.requested_analytics == ("npv",)
    assert not result.complete and not result.core_analytics_complete


@pytest.mark.parametrize(("data", "configured"), [
    (None, False), ("<CalendarAdjustments/>", True), (_INERT, True),
    (_INERT.replace("'TARGET'", "'EUR'"), True),
    (_INERT.replace("'TARGET'", "'TGT'"), True),
    (_adjust(name="Japan", holidays="<Date>2016-02-06</Date>"), True),
    (_adjust(name="UK settlement", holidays="<Date>2016-02-06</Date>"), True),
    (_adjust(name="New Zealand (Wellington)", holidays="<Date>2016-02-06</Date>"), True),
    (_adjust(name="WeekendsOnly", holidays="<Date>2016-02-06</Date>"), True),
    (_adjust(name="NullCalendar", business="<Date>2016-02-06</Date>"), True),
])
def test_absent_empty_and_inert_files_allow_the_same_prepared_reports(tmp_path, monkeypatch, data, configured):
    source = _case(tmp_path, data, configured=configured)
    prepared = reports.OriginalCliReportBundle(
        capability="exposure_linear_lgm_original", entrypoint=source,
        source_sha256=sha256(source.read_bytes()).hexdigest(), requested_analytics=("npv", "cashflow"),
        reports={"npv.csv": "exact npv\n", "flows.csv": "exact signed cashflows\n"},
        complete=True, scope="test", artifacts=(
            dict(name="npv", analytic="npv", status="COMPLETE", requested=True, output_files=("npv.csv",)),
            dict(name="cashflow", analytic="cashflow", status="COMPLETE", requested=True, output_files=("flows.csv",)),
        ),
    )
    def fail_write(*args, **kwargs):
        pytest.fail("the inert check must not mutate QuantLib!")
    monkeypatch.setattr(ql.Calendar, "addHoliday", fail_write)
    monkeypatch.setattr(ql.Calendar, "removeHoliday", fail_write)
    monkeypatch.setattr(reports, "_build_linear_lgm", lambda p: prepared)
    assert reports.build_original_cli_reports(source, prepared.capability) is prepared


def test_dirty_builtin_cannot_supply_pristine_noop_proof(tmp_path):
    source = _case(tmp_path, _INERT)
    target = ql.TARGET()
    prior = tuple(target.addedHolidays()), tuple(target.removedHolidays())
    # Model a pre-existing override by an unrelated QuantLib caller.
    day = ql.Date(8, 2, 2016)
    assert target.isBusinessDay(day)
    target.addHoliday(day)
    try:
        with pytest.raises(ValueError, match="cannot prove pristine calendar"):
            preflight_exposure_calendars(source)
    finally:
        target.removeHoliday(day)
    assert prior == (tuple(target.addedHolidays()), tuple(target.removedHolidays()))


def test_guard_checks_bound_bytes_and_discards_reports_if_calendar_changes(tmp_path, monkeypatch):
    source = _case(tmp_path, _INERT)
    proof = preflight_exposure_calendars(source)
    assert proof.calendar.contents == _INERT.encode()

    def mutate(path):
        path.with_name("adjustments.xml").write_text(_HOLIDAY, encoding="utf-8")
        return reports.OriginalCliReportBundle(
            "exposure_linear_lgm_original", path, sha256(path.read_bytes()).hexdigest(),
            ("npv",), {"npv.csv": "would be stale\n"}, True, "test",
        )

    monkeypatch.setattr(reports, "_build_linear_lgm", mutate)
    bundle = reports.build_original_cli_reports(source, "exposure_linear_lgm_original")
    assert "changed after preflight" in bundle.error and not bundle.reports


def test_failed_calendar_retires_previous_owned_outputs_only(tmp_path, monkeypatch):
    source = _case(tmp_path, _HOLIDAY)
    output = tmp_path / "Output"
    owned = reports.OriginalCliReportBundle(
        "exposure_linear_lgm_original", source, sha256(source.read_bytes()).hexdigest(),
        ("npv", "cashflow"), {"npv.csv": "before\n", "flows.csv": "before\n"}, True, "test",
    )
    reports.publish_original_cli_reports(owned, output)
    user = output / "notes.txt"
    user.write_text("not INGOT's\n", encoding="utf-8")
    invalid = reports.build_original_cli_reports(source, "exposure_linear_lgm_original")
    reports.publish_original_cli_reports(invalid, output)
    manifest = json.loads((output / reports.MANIFEST_FILENAME).read_text())
    assert manifest["computed_report_files"] == []
    assert manifest["error"] == invalid.error
    assert not manifest["complete"] and not manifest["core_analytics_complete"]
    assert not (output / "npv.csv").exists() and not (output / "flows.csv").exists()
    assert user.read_text() == "not INGOT's\n"


def test_actual_process_grid_read_uses_immutable_preflight_bytes_after_aba(tmp_path):
    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.scenario_inputs.ore_exposure_calendar import read_calendar_adjustments

    source = _case(tmp_path, _INERT)
    calendar = source.with_name("adjustments.xml")
    with exposure_calendar_preflight(source, "exposure_linear_lgm_original"):
        calendar.write_text(_HOLIDAY, encoding="utf-8")
        adjustments, raw = read_calendar_adjustments(calendar, ("TARGET",), entrypoint=source)
        assert adjustments == () and raw == _INERT.encode()
        calendar.write_text(_INERT, encoding="utf-8")
    # Outside the guarded transaction the historical standalone model code
    # continues to bind and read its own source.
    calendar.write_text(_HOLIDAY, encoding="utf-8")
    _, raw = read_calendar_adjustments(calendar, ("TARGET",), entrypoint=source)
    assert raw == _HOLIDAY.encode()


def test_absent_calendar_cannot_appear_after_dispatch_is_started(tmp_path):
    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.scenario_inputs.ore_exposure_calendar import read_calendar_adjustments

    source = _case(tmp_path, configured=False)
    calendar = source.with_name("adjustments.xml")
    with exposure_calendar_preflight(source, "exposure_linear_lgm_original"):
        calendar.write_text(_HOLIDAY, encoding="utf-8")
        with pytest.raises(ValueError, match="path differs from preflight"):
            read_calendar_adjustments(calendar, ("TARGET",), entrypoint=source)


def test_parallel_request_bindings_are_separate_and_reset(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.scenario_inputs.ore_exposure_calendar import read_calendar_adjustments

    barrier = Barrier(2, timeout=5)

    def check(index):
        directory = tmp_path / str(index)
        directory.mkdir()
        expected = _INERT if index == 0 else _adjust(holidays="<Date>2016-02-07</Date>")
        source = _case(directory, expected)
        calendar = source.with_name("adjustments.xml")
        with exposure_calendar_preflight(source, "exposure_linear_lgm_original"):
            calendar.write_text(_HOLIDAY, encoding="utf-8")
            barrier.wait()
            assert read_calendar_adjustments(
                calendar, ("TARGET",), entrypoint=source)[1] == expected.encode()
            calendar.write_text(expected, encoding="utf-8")
        calendar.write_text(_HOLIDAY, encoding="utf-8")
        assert read_calendar_adjustments(
            calendar, ("TARGET",), entrypoint=source)[1] == _HOLIDAY.encode()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, (0, 1)))


def test_exact_aliases_are_not_reparsed_as_standalone_uppercase(tmp_path):
    from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
    from ingot.adapters.scenario_inputs.ore_exposure_calendar import read_calendar_adjustments

    data = _adjust(name="GBP", holidays="<Date>2016-02-06</Date>").replace(
        "</CalendarAdjustments>",
        "<Calendar name='GBp'><AdditionalHolidays/><AdditionalBusinessDays>"
        "<Date>2016-02-08</Date></AdditionalBusinessDays></Calendar></CalendarAdjustments>",
    )
    source = _case(tmp_path, data)
    calendar = source.with_name("adjustments.xml")
    with exposure_calendar_preflight(source, "exposure_linear_lgm_original"):
        values, raw = read_calendar_adjustments(calendar, ("GBP",), entrypoint=source)
        assert values == () and raw == data.encode()


def test_deterministic_adjustment_parser_retains_its_existing_name_handling(tmp_path):
    from ingot.adapters.ore_calendar_adjustments import read_calendar_adjustments

    source = _case(tmp_path, _INERT.replace("'TARGET'", "' target '"))
    assert read_calendar_adjustments(source.with_name("adjustments.xml")) == (
        ("target", ("2016-02-06",), ("2016-02-08",)),
    )


@pytest.mark.parametrize("supported", ["exposure_linear_lgm_original", "exposure_ccs_original"])
def test_effective_chf_uses_worker_only_for_supported_exposure(tmp_path, monkeypatch, supported):
    from types import SimpleNamespace

    from ingot.adapters import ordinary_calendar_dispatch
    from ingot.adapters import ore_swap_request

    source = _case(tmp_path, _adjust(name="CHF", holidays="<Date>2019-12-24</Date>"))
    monkeypatch.setattr(ore_swap_request, "requires_fixing_aware_swap_contract", lambda *_, **__: False)
    capability = "market_risk_sensitivity"

    def select_capability(path, *, root):
        assert path == source
        assert root.tag == "ORE"
        assert root.findtext("./Setup/Parameter[@name='calendarAdjustment']") == "adjustments.xml"
        return capability

    monkeypatch.setattr(reports, "select_original_cli_capability", select_capability)
    launches = []
    monkeypatch.setattr(ordinary_calendar_dispatch.subprocess, "run",
                        lambda args, **kwargs: launches.append(args) or SimpleNamespace(returncode=0))
    assert ordinary_calendar_dispatch.launch_if_needed(source, "numpy") is None
    assert launches == []
    capability = supported
    assert ordinary_calendar_dispatch.launch_if_needed(source, "numpy") == 0
    assert launches == [[sys.executable, "-m", "ingot._calendar_worker", str(source),
                         "--scenario-backend", "numpy"]]
    assert ql.Switzerland().isBusinessDay(ql.Date(24, 12, 2019))


@pytest.mark.parametrize("capability", ["exposure_linear_lgm_original", "exposure_ccs_original"])
def test_isolated_chf_override_reaches_the_process_calendar_and_restores(tmp_path, capability):
    import ingot

    data = _adjust(name="CHF", holidays="<Date>2019-12-24</Date>")
    source = _case(tmp_path, data)
    child = """
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import sys
import QuantLib as ql
from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
from ingot.adapters.scenario_inputs.ore_exposure_calendar import (
    read_calendar_adjustments, resolve_process_calendar,
)
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker

source = Path(sys.argv[1])
holiday = ql.Date(24, 12, 2019)
swiss = ql.Switzerland()
assert swiss.isBusinessDay(holiday)
grid = SimpleNamespace(kind="uniform", count=1, spacing=SimpleNamespace(amount=1, unit="M"))
try:
    with _isolated_cli_calendar_worker():
        with exposure_calendar_preflight(source, sys.argv[2]):
            assert swiss.isHoliday(holiday)
            adjustments, raw = read_calendar_adjustments(
                source.with_name("adjustments.xml"), ("CHF",), entrypoint=source,
            )
            assert adjustments == () and raw == source.with_name("adjustments.xml").read_bytes()
            calendar = resolve_process_calendar(("CHF",), date(2019, 12, 23), grid, adjustments)
            assert calendar.advance(ql.Date(23, 12, 2019), 1, ql.Days) == ql.Date(27, 12, 2019)
            raise RuntimeError("exercise cleanup")
except RuntimeError as exc:
    assert str(exc) == "exercise cleanup"
assert swiss.isBusinessDay(holiday)
"""
    package = Path(ingot.__file__).resolve().parent.parent
    bootstrap = f"import sys; sys.path.insert(0, {str(package)!r})\n"
    result = subprocess.run([sys.executable, "-I", "-c", bootstrap + child, str(source), capability],
                            capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    assert ql.Switzerland().isBusinessDay(ql.Date(24, 12, 2019))
