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
    monkeypatch.setattr(job, "_DOCKER", fake_exe)
    inputs = tmp_path / "uploaded"
    (inputs / "Examples/Case/Input").mkdir(parents=True)
    (inputs / "Examples/Case/Output").mkdir()
    (inputs / "Examples/Case/Input/ore.xml").write_text("<ORE/>")
    (inputs / "Examples/Input").mkdir()
    (inputs / "Examples/Input/market.txt").write_text("public test input\n")
    parent = tmp_path / "published"
    parent.mkdir(mode=0o700)
    return dict(runtime_image="sha256:" + "a" * 64, job_root=inputs,
                entrypoint="Examples/Case/Input/ore.xml",
                output_relative="Examples/Case/Output", publish_to=parent / "run-1")


def test_mount_and_limit_contract_and_successful_publication(staged, monkeypatch):
    def run(command, **opts):
        expected = {"--network": "none", "--cap-drop": "ALL", "--pull": "never",
                    "--memory": "2048m", "--memory-swap": "2048m", "--pids-limit": "64"}
        assert all(command[command.index(k) + 1] == v for k, v in expected.items())
        assert "--read-only" in command and "no-new-privileges=true" in command
        assert opts["timeout"] == 120 and opts["env"] == {} and opts["close_fds"]
        mounts = [command[i+1] for i, v in enumerate(command) if v == "--mount"]
        assert len(mounts) == 2 and mounts[0].endswith("destination=/job,readonly")
        fields = dict(x.split("=", 1) for x in mounts[1].split(","))
        assert fields["destination"] == "/job/Examples/Case/Output"
        assert command[-1] == "/job/Examples/Case/Input/ore.xml"
        (Path(fields["source"]) / "npv.csv").write_text("trade,npv\npublic_fixture,0\n")
        return CompletedProcess(command, 0)

    monkeypatch.setattr(job.subprocess, "run", run)
    assert job.run_isolated_job(**staged) == staged["publish_to"]
    assert (staged["publish_to"] / "npv.csv").is_file()
    assert not list((staged["job_root"] / staged["output_relative"]).iterdir())


@pytest.mark.parametrize("timeout", [False, True])
def test_worker_failure_never_publishes_partial_output(staged, monkeypatch, timeout):
    def run(command, **opts):
        if "rm" in command:
            return CompletedProcess(command, 0)
        mounts = [command[i+1] for i, v in enumerate(command) if v == "--mount"]
        fields = dict(x.split("=", 1) for x in mounts[1].split(","))
        (Path(fields["source"]) / "partial.csv").touch()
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
    with pytest.raises(job.IsolatedJobError, match="require a non-root Linux"):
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


def test_cannot_select_a_remote_or_mutable_image(staged):
    staged["runtime_image"] = "python:latest"
    with pytest.raises(job.IsolatedJobError, match="locally loaded image ID"):
        job.run_isolated_job(**staged)
