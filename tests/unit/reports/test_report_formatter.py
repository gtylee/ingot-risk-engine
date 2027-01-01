"""Selection and failure guarantees run on a pure-Python install too."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from ingot.reports import formatting
from ingot.reports.minimal_setup_simulation import (
    AggregationScenarioReportValues, stream_aggregation_scenario_data_report,
)
from ingot.reports.publication import publish_report_generation


def _report():
    return stream_aggregation_scenario_data_report(AggregationScenarioReportValues(
        (date(2026, 1, 1), date(2026, 1, 2)), (4,), ((0, "α"),),
        (("α", np.array([[1.0], [2.0]])),),
    ))


def _publish(directory, reports):
    publish_report_generation(reports, directory, manifest_name="receipt.json",
                              schema="test", metadata={"complete": True})


@pytest.mark.parametrize("reason", ["missing", "loader", "version", "missing_function"])
def test_unavailable_before_work(monkeypatch, reason):
    def load(_):
        if reason == "missing":
            raise ModuleNotFoundError
        if reason == "loader":
            raise OSError
        return SimpleNamespace(FORMAT_ABI=99 if reason == "version" else 1,
                               scenario=bytes, signed_cube=bytes if reason == "version" else None)

    monkeypatch.setattr(formatting, "import_module", load)
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", "auto")
    expected = b"".join(_report().iter_bytes())
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", "python")
    assert b"".join(_report().iter_bytes()) == expected
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", "native")
    with pytest.raises(ValueError, match="unavailable or incompatible"):
        list(_report().iter_bytes())
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", "other")
    with pytest.raises(ValueError, match="auto, python or native"):
        list(_report().iter_bytes())


@pytest.mark.parametrize("mode", ["auto", "native"])
@pytest.mark.parametrize("previous", [False, True])
def test_late_fault_never_reselects_or_publishes(tmp_path, monkeypatch, mode, previous):
    if previous:
        _publish(tmp_path, {"prior.csv": "prior", "first.gz": b"old"})

    def snapshot():
        return {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    before = snapshot()
    calls, loads = [], []

    def convert(*args):
        calls.append(args)
        monkeypatch.setenv("INGOT_REPORT_FORMATTER", "python")
        if len(calls) == 4:
            raise ValueError("failed in second file")
        return b"partial"

    def load(name):
        loads.append(name)
        return SimpleNamespace(FORMAT_ABI=1, scenario=convert, signed_cube=convert)

    monkeypatch.setattr(formatting, "import_module", load)
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", mode)
    reports = {"first.gz": _report(), "second.gz": _report()}
    with pytest.raises(ValueError, match="failed in second file"):
        _publish(tmp_path, reports)
    assert loads == ["ingot_report_native"]
    assert len(calls) == 4 and before == snapshot()
    _publish(tmp_path, reports)
    assert len(calls) == 4 and (tmp_path / "receipt.json").is_file()


@pytest.mark.parametrize("fault", [None, "worker", "owner"])
def test_separate_staging_shares_one_writer_and_joins_before_rollback(tmp_path, monkeypatch, fault):
    from threading import Event, get_ident
    from ingot.reports.chunks import ReportChunks, _IndependentAggregation

    _publish(tmp_path, {"first.gz": b"old", "extra.csv": "previous"})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    entered, release, finished = Event(), Event(), Event()
    writer = SimpleNamespace(FORMAT_ABI=1, scenario=bytes, signed_cube=bytes)
    loads = []
    owner = get_ident()

    def load(name):
        loads.append(name)
        return writer

    def independent():
        assert get_ident() != owner
        assert formatting.block_writer() is writer
        entered.set()
        try:
            yield b"first"
            assert release.wait(10)
            if fault == "worker":
                raise ValueError("worker failed")
            yield b"last"
        finally:
            finished.set()

    def other():
        assert get_ident() == owner
        assert entered.wait(10)
        assert formatting.block_writer() is writer
        release.set()
        if fault == "owner":
            raise ValueError("owner failed")
        yield b"next"

    monkeypatch.setattr(formatting, "import_module", load)
    monkeypatch.setenv("INGOT_REPORT_FORMATTER", "auto")
    reports = {"other.csv": ReportChunks(other), "first.gz": _IndependentAggregation(independent)}
    if fault:
        with pytest.raises(ValueError, match=f"{fault} failed"):
            _publish(tmp_path, reports)
        assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    else:
        _publish(tmp_path, reports)
        assert (tmp_path / "first.gz").read_bytes() == b"firstlast"
        assert (tmp_path / "other.csv").read_bytes() == b"next"
    assert finished.is_set()
    assert loads == ["ingot_report_native"]
