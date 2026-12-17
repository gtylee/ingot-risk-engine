"""Isolated launcher contracts; kernel namespace acceptance is separate."""
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

import pytest

from ingot import isolated_job as job


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(job.sys, "platform", "linux")
    fake_exe = tmp_path / "operator-binary"
    fake_exe.touch()
    monkeypatch.setattr(job, "_BWRAP", fake_exe)
    monkeypatch.setattr(job, "_PRLIMIT", fake_exe)
    runtime = tmp_path / "runtime"
    for p in ("job", "dev", "proc", "tmp", "usr/bin"):
        (runtime / p).mkdir(parents=True, exist_ok=True)
    (runtime / "usr/bin/python3").touch()
    inputs = tmp_path / "uploaded"
    (inputs / "Examples/Case/Input").mkdir(parents=True)
    (inputs / "Examples/Case/Output").mkdir()
    (inputs / "Examples/Case/Input/ore.xml").write_text("<ORE/>")
    (inputs / "Examples/Input").mkdir()
    (inputs / "Examples/Input/market.txt").write_text("public test input\n")
    parent = tmp_path / "published"
    parent.mkdir(mode=0o700)
    return dict(runtime_root=runtime, job_root=inputs,
                entrypoint="Examples/Case/Input/ore.xml",
                output_relative="Examples/Case/Output", publish_to=parent / "run-1")


def test_mount_and_limit_contract_and_successful_publication(staged, monkeypatch):
    def run(command, **opts):
        assert "--unshare-all" in command and "--share-net" not in command
        assert all(x in command for x in ("--clearenv", "--disable-userns",
                                          "--die-with-parent", "--cap-drop"))
        assert f"--as={2048 * 1024**2}" in command
        assert command.count("--ro-bind") == 2
        assert command.count("--bind") == 1
        assert opts["timeout"] == 120 and opts["env"] == {} and opts["close_fds"]
        w = command.index("--bind")
        assert command[w + 2] == "/job/Examples/Case/Output"
        assert command[-1] == "/job/Examples/Case/Input/ore.xml"
        (Path(command[w + 1]) / "npv.csv").write_text("trade,npv\npublic_fixture,0\n")
        return CompletedProcess(command, 0)

    monkeypatch.setattr(job.subprocess, "run", run)
    assert job.run_isolated_job(**staged) == staged["publish_to"]
    assert (staged["publish_to"] / "npv.csv").is_file()
    assert not list((staged["job_root"] / staged["output_relative"]).iterdir())


@pytest.mark.parametrize("timeout", [False, True])
def test_worker_failure_never_publishes_partial_output(staged, monkeypatch, timeout):
    def run(command, **opts):
        (Path(command[command.index("--bind") + 1]) / "partial.csv").touch()
        if timeout:
            raise TimeoutExpired(command, opts["timeout"])
        return CompletedProcess(command, 255)

    monkeypatch.setattr(job.subprocess, "run", run)
    with pytest.raises(job.IsolatedJobError, match="budget|nothing published"):
        job.run_isolated_job(**staged)
    assert not staged["publish_to"].exists()
    assert not list(staged["publish_to"].parent.iterdir())


def test_unavailable_backend_never_falls_back(staged, monkeypatch):
    monkeypatch.setattr(job.sys, "platform", "darwin")
    with pytest.raises(job.IsolatedJobError, match="require Linux"):
        job.run_isolated_job(**staged)


def test_output_can_never_be_published_back_into_source(staged):
    staged["publish_to"] = staged["job_root"] / "new-output"
    with pytest.raises(job.IsolatedJobError, match="disjoint"):
        job.run_isolated_job(**staged)


def test_input_tree_constraint_and_empty_write_mount(staged):
    path = staged["job_root"] / staged["output_relative"] / "previous.csv"
    path.write_text("old test receipt")
    with pytest.raises(job.IsolatedJobError, match="empty directory"):
        job.run_isolated_job(**staged)


def test_input_budget_applies_before_worker_setup(staged, monkeypatch):
    monkeypatch.setattr(job, "_MAX_INPUT_BYTES", 2)
    with pytest.raises(job.IsolatedJobError, match="byte budget"):
        job.run_isolated_job(**staged)


def test_limits_must_be_explicit_positive_bounded_integers():
    with pytest.raises(job.IsolatedJobError, match="wall_seconds"):
        job.JobLimits(wall_seconds=0)
    with pytest.raises(job.IsolatedJobError, match="memory_mib"):
        job.JobLimits(memory_mib=True)
