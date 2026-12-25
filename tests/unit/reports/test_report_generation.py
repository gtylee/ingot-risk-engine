"""Current-generation receipts, ownership and transactional publication."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pytest

from ingot.adapters.original_cli_reports import (
    MANIFEST_FILENAME, OriginalCliReportBundle, publish_original_cli_reports,
)
from ingot.reports import publication


def _bundle(path: Path, reports, *, complete: bool, error=None):
    return OriginalCliReportBundle("test", path / "run.xml", "0" * 64,
                                   ("npv", "xva"), reports, complete,
                                   "test report generation", error=error)


def _receipt(output: Path):
    return json.loads((output / MANIFEST_FILENAME).read_text(encoding="utf-8"))


def _assert_current(output: Path, reports, *, complete):
    receipt = _receipt(output)
    assert receipt["schema"] == "ingot-original-cli-report-manifest-v2"
    assert receipt["complete"] is complete
    assert receipt["computed_report_files"] == list(reports)
    assert set(receipt["report_sha256"]) == set(reports)
    for name, value in reports.items():
        data = value.encode("utf-8") if isinstance(value, str) else value
        assert (output / name).read_bytes() == data
        assert receipt["report_sha256"][name] == sha256(data).hexdigest()
    assert receipt["generation_id"]
    assert not list(output.glob(".ingot-report-generation-*"))
    assert not list(output.glob(".*.publish.lock"))
    return receipt


def test_complete_partial_complete_generation_retires_reports(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "user.txt").write_text("do not touch")
    (output / "user.csv").write_text("user-owned report")
    first = {"npv.csv": "NPV\n1\n", "xva.csv": "CVA\n2\n", "cube.csv.gz": b"binary"}
    result = publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    initial = _assert_current(output, first, complete=True)
    assert result["published_report_names"] == (*first, MANIFEST_FILENAME)

    partial = {"npv.csv": "NPV\n3\n"}
    result = publish_original_cli_reports(_bundle(tmp_path, partial, complete=False), output)
    second = _assert_current(output, partial, complete=False)
    assert initial["generation_id"] != second["generation_id"]
    assert not (output / "xva.csv").exists()
    assert not (output / "cube.csv.gz").exists()
    assert result["ordinary_request_complete"] is False

    final = {"npv.csv": "NPV\n4\n", "other.csv": "CVA\n5\n"}
    result = publish_original_cli_reports(_bundle(tmp_path, final, complete=True), output)
    third = _assert_current(output, final, complete=True)
    assert third["generation_id"] != second["generation_id"]
    assert result["ordinary_request_complete"] is True
    assert result["diagnostic"] == ""
    assert set(p.name for p in output.iterdir()) == {*final, MANIFEST_FILENAME, "user.txt", "user.csv"}
    assert (output / "user.txt").read_text() == "do not touch"
    assert (output / "user.csv").read_text() == "user-owned report"


def test_failed_computation_publishes_empty_incomplete_generation(tmp_path):
    output = tmp_path / "output"
    publish_original_cli_reports(_bundle(tmp_path, {"xva.csv": "old"}, complete=True), output)
    result = publish_original_cli_reports(
        _bundle(tmp_path, {}, complete=False, error="model failed"), output)
    receipt = _assert_current(output, {}, complete=False)
    assert not (output / "xva.csv").exists()
    assert receipt["error"] == result["diagnostic"] == "model failed"


def test_retirement_preserves_modified_file_and_symlink(tmp_path):
    output = tmp_path / "output"
    initial = {"xva.csv": "old", "cube.csv.gz": b"old", "other.csv": "old"}
    publish_original_cli_reports(_bundle(tmp_path, initial, complete=True), output)
    user = tmp_path / "user-file.txt"
    user.write_text("user")
    (output / "xva.csv").write_text("edited by user")
    (output / "cube.csv.gz").unlink()
    (output / "cube.csv.gz").symlink_to(user)
    new = {"npv.csv": "new"}
    publish_original_cli_reports(_bundle(tmp_path, new, complete=False), output)
    receipt = _assert_current(output, new, complete=False)
    assert receipt["retained_unowned_report_files"] == ["cube.csv.gz", "xva.csv"]
    assert (output / "xva.csv").read_text() == "edited by user"
    assert (output / "cube.csv.gz").is_symlink()
    assert user.read_text() == "user"
    assert not (output / "other.csv").exists()


def test_legacy_unhashed_receipt_does_not_authorize_retirement(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "xva.csv").write_text("prior unproven result")
    (output / MANIFEST_FILENAME).write_text(json.dumps({
        "schema": "ingot-original-cli-report-manifest-v1", "complete": False,
        "computed_report_files": ["xva.csv"],
    }))
    reports = {"npv.csv": "new"}
    publish_original_cli_reports(_bundle(tmp_path, reports, complete=True), output)
    _assert_current(output, reports, complete=True)
    assert (output / "xva.csv").read_text() == "prior unproven result"


@pytest.mark.parametrize("failure", ["stage", "retirement", "report", "receipt"])
def test_publication_failure_rolls_back_previous_generation(tmp_path, monkeypatch, failure):
    output = tmp_path / "output"
    first = {"npv.csv": "old", "xva.csv": "old"}
    publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    old_receipt = (output / MANIFEST_FILENAME).read_bytes()
    (output / "user.txt").write_text("user")
    # Explicit current targets can replace regular files, but rollback must
    # restore even a target not owned by the preceding generation.
    (output / "new.csv").write_text("user's prior file")
    original_replace, original_stage = publication.os.replace, publication._stage_file
    injected = False

    def failing_replace(source, destination):
        nonlocal injected
        source, destination = Path(source), Path(destination)
        fail_now = (
            failure == "retirement" and source.name == "xva.csv" and destination.parent.name == "backup"
            or failure == "report" and source.parent.name == "new" and source.name == "new.csv"
            or failure == "receipt" and source.parent.name == "new" and source.name == MANIFEST_FILENAME
        )
        if source.parent.name == "new":
            # Never expose a success receipt with a mixture of old and new bytes.
            assert not (output / MANIFEST_FILENAME).exists()
        if not injected and fail_now:
            injected = True
            raise OSError("injected publication failure")
        return original_replace(source, destination)

    def failing_stage(path, contents):
        nonlocal injected
        if failure == "stage" and path.name == "new.csv":
            injected = True
            raise OSError("injected publication failure")
        return original_stage(path, contents)

    monkeypatch.setattr(publication.os, "replace", failing_replace)
    monkeypatch.setattr(publication, "_stage_file", failing_stage)
    with pytest.raises(OSError, match="injected"):
        publish_original_cli_reports(_bundle(
            tmp_path, {"npv.csv": "new", "new.csv": "new"}, complete=False), output)
    assert injected
    assert (output / MANIFEST_FILENAME).read_bytes() == old_receipt
    _assert_current(output, first, complete=True)
    assert (output / "user.txt").read_text() == "user"
    assert (output / "new.csv").read_text() == "user's prior file"


def test_malformed_previous_receipt_fails_closed(tmp_path):
    outside = tmp_path / "private.txt"
    outside.write_text("private")
    output = tmp_path / "output"
    output.mkdir()
    receipt = output / MANIFEST_FILENAME
    initial = json.dumps({"schema": "ingot-original-cli-report-manifest-v2",
                          "complete": True, "computed_report_files": ["../private.txt"],
                          "report_sha256": {"../private.txt": sha256(b"private").hexdigest()}})
    receipt.write_text(initial)
    with pytest.raises(ValueError, match="unsafe"):
        publish_original_cli_reports(_bundle(tmp_path, {"npv.csv": "new"}, complete=True), output)
    assert outside.read_text() == "private"
    assert receipt.read_text() == initial
    assert not (output / "npv.csv").exists()


def test_symlink_current_target_fails_before_retirement(tmp_path):
    output = tmp_path / "output"
    initial = {"xva.csv": "old"}
    publish_original_cli_reports(_bundle(tmp_path, initial, complete=True), output)
    outside = tmp_path / "user.txt"
    outside.write_text("user")
    (output / "npv.csv").symlink_to(outside)
    with pytest.raises(ValueError, match="regular file"):
        publish_original_cli_reports(
            _bundle(tmp_path, {"npv.csv": "new"}, complete=False), output)
    _assert_current(output, initial, complete=True)
    assert outside.read_text() == "user"


@pytest.mark.parametrize("complete", [False, True])
def test_manifest_name_reserved_for_all_generations(tmp_path, complete):
    with pytest.raises(ValueError, match="invalid identity or outputs"):
        _bundle(tmp_path, {MANIFEST_FILENAME.upper(): "not a receipt"}, complete=complete)


def test_publication_reservation_blocks_second_writer(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    lock = output / f".{MANIFEST_FILENAME}.publish.lock"
    lock.write_bytes(b"other writer")
    with pytest.raises(ValueError, match="reservation"):
        publish_original_cli_reports(_bundle(tmp_path, {"npv.csv": "new"}, complete=True), output)
    assert lock.read_bytes() == b"other writer"
    assert not (output / "npv.csv").exists()


def test_failed_rollback_keeps_recovery_files_not_success_receipt(tmp_path, monkeypatch):
    output = tmp_path / "output"
    first = {"npv.csv": "old", "xva.csv": "old"}
    publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    old_receipt = (output / MANIFEST_FILENAME).read_bytes()
    original_replace = publication.os.replace

    def failing_replace(source, destination):
        source, destination = Path(source), Path(destination)
        if source.parent.name == "new" or source.parent.name == "backup":
            raise OSError("filesystem failure")
        return original_replace(source, destination)

    monkeypatch.setattr(publication.os, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="recover the previous generation"):
        publish_original_cli_reports(
            _bundle(tmp_path, {"npv.csv": "new"}, complete=False), output)
    assert not (output / MANIFEST_FILENAME).exists()
    recovery, = output.glob(".ingot-report-generation-*")
    assert (recovery / "backup" / MANIFEST_FILENAME).read_bytes() == old_receipt
    assert (recovery / "backup" / "xva.csv").read_text() == "old"
    assert (output / f".{MANIFEST_FILENAME}.publish.lock").is_file()


def test_report_rename_with_different_case_retires_previous_name(tmp_path):
    output = tmp_path / "output"
    publish_original_cli_reports(_bundle(tmp_path, {"XVA.csv": "old"}, complete=True), output)
    new = {"xva.csv": "new"}
    publish_original_cli_reports(_bundle(tmp_path, new, complete=True), output)
    _assert_current(output, new, complete=True)
    assert {p.name for p in output.iterdir()} == {*new, MANIFEST_FILENAME}


def test_streamed_generation_hashes_actual_once_and_captures_receipt_metadata(tmp_path):
    from ingot.reports.chunks import ReportChunks

    output = tmp_path / "output"
    meta = {"complete": True, "scope": {"ids": ["before"]}}
    expected = {"raw.csv": "id,value\nβ,12\n"}
    calls = []

    def stream():
        calls.append(1)
        assert (output / f".{MANIFEST_FILENAME}.publish.lock").exists()
        meta["scope"]["ids"].append("after")
        yield b"id,value\n"
        yield "β,12\n".encode()

    content = {"raw.csv": ReportChunks(stream)}
    publication.publish_report_generation(
        content, output, manifest_name=MANIFEST_FILENAME,
        schema="ingot-original-cli-report-manifest-v2", metadata=meta)
    receipt = _assert_current(output, expected, complete=True)
    assert calls == [1]
    assert receipt["scope"] == {"ids": ["before"]}
    # The ownership receipt is identical to eager publication of the same bytes.
    assert (output / MANIFEST_FILENAME).read_text() == publication.render_generation_receipt(
        expected, manifest_name=MANIFEST_FILENAME, schema=receipt["schema"],
        metadata={"complete": True, "scope": {"ids": ["before"]}})


@pytest.mark.parametrize("failure", ["exception", "bad_type", "symlink"])
def test_streaming_failure_leaves_previous_generation_and_user_files(tmp_path, failure):
    from ingot.reports.chunks import ReportChunks

    output = tmp_path / "output"
    first = {"npv.csv": "previous", "obsolete.csv": b"prior"}
    publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    receipt = (output / MANIFEST_FILENAME).read_bytes()
    outside = tmp_path / "user.txt"
    outside.write_text("untouched")

    def stream():
        assert (output / MANIFEST_FILENAME).read_bytes() == receipt
        yield b"partially staged"
        assert (output / "npv.csv").read_text() == "previous"
        if failure == "exception":
            raise OSError("injected stream failure")
        if failure == "bad_type":
            yield bytearray(b"not immutable")
        else:
            # Destination changed externally while the stream was staged.
            (output / "new.csv").symlink_to(outside)
            yield b"complete"

    with pytest.raises((OSError, ValueError), match="injected stream failure|chunks must be bytes|regular file"):
        publish_original_cli_reports(_bundle(tmp_path, {
            "npv.csv": "new", "new.csv": ReportChunks(stream)}, complete=True), output)
    assert (output / MANIFEST_FILENAME).read_bytes() == receipt
    _assert_current(output, first, complete=True)
    assert outside.read_text() == "untouched"
    assert (output / "new.csv").is_symlink() if failure == "symlink" else not (output / "new.csv").exists()


def test_late_stream_failure_rolls_back_previous_generation(tmp_path):
    from ingot.reports.chunks import ReportChunks

    output = tmp_path / "output"
    first = {"npv.csv": "previous", "obsolete.csv": b"prior"}
    publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    receipt = (output / MANIFEST_FILENAME).read_bytes()
    yielded = 0

    def stream():
        nonlocal yielded
        for index in range(96):
            yielded += 1
            yield f"{index:03d},".encode() + b"x" * 32768 + b"\n"
        raise OSError("injected late stream failure")

    with pytest.raises(OSError, match="injected late stream failure"):
        publish_original_cli_reports(_bundle(tmp_path, {
            "npv.csv": "replacement", "raw.csv": ReportChunks(stream)}, complete=True), output)

    assert yielded == 96
    assert (output / MANIFEST_FILENAME).read_bytes() == receipt
    _assert_current(output, first, complete=True)
    assert not (output / "raw.csv").exists()


def test_streaming_short_write_fails_before_commit(tmp_path, monkeypatch):
    from ingot.reports.chunks import ReportChunks

    output = tmp_path / "output"
    first = {"npv.csv": "previous"}
    publish_original_cli_reports(_bundle(tmp_path, first, complete=True), output)
    old_receipt = (output / MANIFEST_FILENAME).read_bytes()
    original_open = Path.open

    class ShortWrite:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def write(self, block):
            self.stream.write(block[:1])
            return 1

    def short_open(path, *args, **kwargs):
        result = original_open(path, *args, **kwargs)
        if path.name == "raw.csv" and path.parent.name == "new":
            return ShortWrite(result)
        return result

    monkeypatch.setattr(Path, "open", short_open)
    with pytest.raises(OSError, match="short write"):
        publish_original_cli_reports(_bundle(tmp_path, {
            "raw.csv": ReportChunks(lambda: iter((b"longer",)))}, complete=True), output)
    assert (output / MANIFEST_FILENAME).read_bytes() == old_receipt
    _assert_current(output, first, complete=True)


def test_streamed_owned_file_retired_only_when_matching_digest(tmp_path):
    from ingot.reports.chunks import ReportChunks

    output = tmp_path / "output"
    chunks = ReportChunks(lambda: iter((b"zero", b"one")))
    publish_original_cli_reports(_bundle(tmp_path, {
        "owned.csv": chunks, "edited.csv": chunks}, complete=True), output)
    (output / "edited.csv").write_bytes(b"user")
    final = {"npv.csv": "new"}
    publish_original_cli_reports(_bundle(tmp_path, final, complete=False), output)
    receipt = _assert_current(output, final, complete=False)
    assert not (output / "owned.csv").exists()
    assert (output / "edited.csv").read_bytes() == b"user"
    assert receipt["retained_unowned_report_files"] == ["edited.csv"]
