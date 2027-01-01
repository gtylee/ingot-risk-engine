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
    (inputs / "Examples/Case/Input/ore.xml").write_text(
        '<ORE><Setup><Parameter name="inputPath">Input</Parameter>'
        '<Parameter name="outputPath">Output</Parameter></Setup></ORE>')
    (inputs / "Examples/Input").mkdir()
    (inputs / "Examples/Input/market.txt").write_text("public test input\n")
    parent = tmp_path / "published"
    parent.mkdir(mode=0o700)
    return dict(runtime_image="sha256:" + "a" * 64, job_root=inputs,
                entrypoint="Examples/Case/Input/ore.xml", launch_relative="Examples/Case",
                output_relative="Examples/Case/Output", publish_to=parent / "run-1")


class FakeDaemon:
    container_id = "b" * 64

    def __init__(self, *, fail=None, cleanup=True, volumes="null"):
        self.fail, self.cleanup, self.volumes = fail, cleanup, volumes
        self.commands = []
        self.stage = None

    def __call__(self, command, **opts):
        self.commands.append(command)
        action = command[3]
        if action == "image":
            return CompletedProcess(command, 0, self.volumes)
        if action == "create":
            mounts = [command[i + 1] for i, v in enumerate(command) if v == "--mount"]
            fields = dict(x.split("=", 1) for x in mounts[1].split(","))
            self.stage = Path(fields["source"])
            if self.fail == "create-timeout":
                raise TimeoutExpired(command, opts["timeout"])
            return CompletedProcess(command, 0, self.container_id + "\n")
        if action == "start":
            assert opts["stdout"] == job.subprocess.DEVNULL
            (self.stage / "npv.csv").write_text("trade,npv\npublic_fixture,0\n")
            if self.fail == "start-timeout":
                raise TimeoutExpired(command, opts["timeout"])
            if self.fail == "interrupt":
                raise KeyboardInterrupt
            return CompletedProcess(command, 255 if self.fail else 0)
        if action == "container":
            return CompletedProcess(command, 0, '{"Status":"exited","Running":false,"ExitCode":0}')
        if action == "rm":
            return CompletedProcess(command, 0 if self.cleanup else 1, "")
        if action == "ps":
            return CompletedProcess(command, 0, "" if self.cleanup else self.container_id)
        raise AssertionError(action)


@pytest.fixture
def portable_publish(monkeypatch):
    # Production specifically requires Linux renameat2. Unit tests verify the
    # lifecycle with no actual runtime and a simulated atomic publication.
    def no_replace(stage, dest):
        if dest.exists() or dest.is_symlink():
            raise job.IsolatedJobError("publication destination changed during the job")
        stage.rename(dest)
    monkeypatch.setattr(job, "_publish_noreplace", no_replace)


def test_mount_and_limit_contract_and_successful_publication(staged, monkeypatch, portable_publish):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    assert job.run_isolated_job(**staged) == staged["publish_to"]
    command = next(c for c in daemon.commands if c[3] == "create")
    expected = {"--network": "none", "--cap-drop": "ALL", "--pull": "never",
                "--memory": "2048m", "--memory-swap": "2048m", "--pids-limit": "64"}
    assert all(command[command.index(k) + 1] == v for k, v in expected.items())
    assert "--read-only" in command and "no-new-privileges=true" in command and "--no-healthcheck" in command
    assert command[command.index("--workdir") + 1] == "/job/Examples/Case"
    mounts = [command[i+1] for i, v in enumerate(command) if v == "--mount"]
    assert len(mounts) == 2 and mounts[0].endswith("destination=/job,bind-recursive=disabled,readonly")
    assert str(staged["job_root"]) not in mounts[0]
    assert command[-1] == "/job/Examples/Case/Input/ore.xml"
    assert [c[3] for c in daemon.commands] == ["image", "create", "start", "container", "rm", "ps", "ps"]
    assert (staged["publish_to"] / "npv.csv").is_file()
    assert not list((staged["job_root"] / staged["output_relative"]).iterdir())


@pytest.mark.parametrize("fail", ["failed", "start-timeout", "interrupt"])
def test_worker_failure_never_publishes_partial_output(staged, monkeypatch, portable_publish, fail):
    daemon = FakeDaemon(fail=fail)
    monkeypatch.setattr(job.subprocess, "run", daemon)
    with pytest.raises(KeyboardInterrupt if fail == "interrupt" else job.IsolatedJobError):
        job.run_isolated_job(**staged)
    assert [c[3] for c in daemon.commands][-3:] == ["rm", "ps", "ps"]
    assert not staged["publish_to"].exists()
    assert not list(staged["publish_to"].parent.iterdir())


@pytest.mark.parametrize("fail,cleanup", [("create-timeout", True), (None, False)])
def test_uncertain_lifecycle_quarantines_even_if_create_not_visible(staged, monkeypatch, fail, cleanup):
    daemon = FakeDaemon(fail=fail, cleanup=cleanup)
    monkeypatch.setattr(job.subprocess, "run", daemon)
    with pytest.raises(job.IsolatedJobError, match="cleanup uncertain; quarantined"):
        job.run_isolated_job(**staged)
    assert not staged["publish_to"].exists()
    work, = staged["publish_to"].parent.iterdir()
    assert (work / "input").is_dir() and (work / "results").is_dir()
    assert (work / "quarantine.json").is_file()


def test_exit_receipt_and_id_absence_are_both_required(staged, monkeypatch):
    daemon = FakeDaemon()
    def still_exists(command, **opts):
        if command[3] == "container":
            return CompletedProcess(command, 0, '{"Status":"running","Running":true,"ExitCode":0}')
        if command[3] == "ps" and command[-1].startswith("id="):
            return CompletedProcess(command, 0, daemon.container_id)
        return daemon(command, **opts)
    monkeypatch.setattr(job.subprocess, "run", still_exists)
    with pytest.raises(job.IsolatedJobError, match="cleanup uncertain"):
        job.run_isolated_job(**staged)
    assert not staged["publish_to"].exists()


def test_exit_receipt_required_even_when_cleanup_succeeds(staged, monkeypatch):
    daemon = FakeDaemon()
    def unconfirmed(command, **opts):
        if command[3] == "container":
            return CompletedProcess(command, 0, '{"Status":"running","Running":true,"ExitCode":0}')
        return daemon(command, **opts)
    monkeypatch.setattr(job.subprocess, "run", unconfirmed)
    with pytest.raises(job.IsolatedJobError, match="exit state not confirmed"):
        job.run_isolated_job(**staged)
    assert not list(staged["publish_to"].parent.iterdir())


def test_runtime_declared_volume_refuses_before_create(staged, monkeypatch):
    daemon = FakeDaemon(volumes='{"/data":{}}')
    monkeypatch.setattr(job.subprocess, "run", daemon)
    with pytest.raises(job.IsolatedJobError, match="anonymous writable volumes"):
        job.run_isolated_job(**staged)
    assert [c[3] for c in daemon.commands] == ["image"]


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "shared-writable"])
def test_snapshot_rejects_untrusted_entries(staged, kind):
    source = staged["job_root"] / "Examples/Input/market.txt"
    bad = source.with_name("bad.txt")
    if kind == "symlink":
        bad.symlink_to(source)
    elif kind == "hardlink":
        bad.hardlink_to(source)
    else:
        source.chmod(0o666)
    with pytest.raises(job.IsolatedJobError, match="operator-owned|regular files"):
        job.run_isolated_job(**staged)
    assert not list(staged["publish_to"].parent.iterdir())


def test_snapshot_uses_private_bytes_not_late_source_mutation(staged, monkeypatch, portable_publish):
    daemon = FakeDaemon()
    source = staged["job_root"] / "Examples/Input/market.txt"
    def mutate(command, **opts):
        if command[3] == "create":
            source.write_text("late change")
            mount = command[command.index("--mount") + 1]
            path = Path(dict(x.split("=", 1) for x in mount.split(",") if "=" in x)["source"])
            assert (path / "Examples/Input/market.txt").read_text() == "public test input\n"
        return daemon(command, **opts)
    monkeypatch.setattr(job.subprocess, "run", mutate)
    job.run_isolated_job(**staged)


def test_publish_collision_keeps_existing_destination(staged, monkeypatch, portable_publish):
    daemon = FakeDaemon()
    def collide(command, **opts):
        if command[3] == "start":
            staged["publish_to"].mkdir()
            (staged["publish_to"] / "existing").touch()
        return daemon(command, **opts)
    monkeypatch.setattr(job.subprocess, "run", collide)
    with pytest.raises(job.IsolatedJobError, match="destination changed"):
        job.run_isolated_job(**staged)
    assert [x.name for x in staged["publish_to"].iterdir()] == ["existing"]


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


@pytest.mark.parametrize("launch", ["/etc", "../escape", "Examples/Case/Output", "missing"])
def test_unsafe_launch_refuses_before_docker(staged, monkeypatch, launch):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    staged["launch_relative"] = launch
    with pytest.raises(job.IsolatedJobError, match="launch directory"):
        job.run_isolated_job(**staged)
    assert daemon.commands == []


@pytest.mark.parametrize("key,value", [("inputPath", "/etc"), ("inputPath", "../../../escape"),
                                       ("outputPath", "../Output"), ("outputPath", "Different")])
def test_setup_binding_refuses_escape_or_wrong_output_mount(staged, monkeypatch, key, value):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    xml = staged["job_root"] / staged["entrypoint"]
    text = xml.read_text()
    old = "Input" if key == "inputPath" else "Output"
    xml.write_text(text.replace(f'name="{key}">{old}', f'name="{key}">{value}'))
    with pytest.raises(job.IsolatedJobError, match="Setup|outputPath"):
        job.run_isolated_job(**staged)
    assert daemon.commands == []


def test_nested_shared_setup_input_is_bound_to_launch(staged, monkeypatch, portable_publish):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    xml = staged["job_root"] / staged["entrypoint"]
    xml.write_text(xml.read_text().replace('name="inputPath">Input', 'name="inputPath">../Input'))
    job.run_isolated_job(**staged)
    assert daemon.commands


def test_postpublication_cleanup_failure_keeps_success_and_receipt(staged, monkeypatch, portable_publish, capsys):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    def blocked(*args):
        raise PermissionError("simulated worker-owned mode 000 directory")
    monkeypatch.setattr(job.shutil, "rmtree", blocked)
    assert job.run_isolated_job(**staged) == staged["publish_to"]
    assert (staged["publish_to"] / "npv.csv").is_file()
    work, = staged["publish_to"].parent.glob(".ingot-job-*")
    assert '"published": true' in (work / "quarantine.json").read_text()
    assert "cleanup incomplete" in capsys.readouterr().err


def test_root_default_launch(staged, monkeypatch, portable_publish):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    staged["job_root"] /= "Examples/Case"
    staged["entrypoint"] = "Input/ore.xml"
    staged["output_relative"] = "Output"
    del staged["launch_relative"]
    job.run_isolated_job(**staged)
    create = next(c for c in daemon.commands if c[3] == "create")
    assert create[create.index("--workdir") + 1] == "/job"


def test_host_setup_parser_rejects_dtd_before_docker(staged, monkeypatch):
    daemon = FakeDaemon()
    monkeypatch.setattr(job.subprocess, "run", daemon)
    xml = staged["job_root"] / staged["entrypoint"]
    xml.write_text('<!DOCTYPE ORE [<!ENTITY a "Input">]>' + xml.read_text())
    with pytest.raises(job.IsolatedJobError, match="DTD or entity"):
        job.run_isolated_job(**staged)
    assert daemon.commands == []
