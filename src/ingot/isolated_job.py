"""Optional Linux runner for operator-staged ORE jobs.

This is a separate entry point so ordinary local CLI and Python API semantics
remain unchanged. The operator supplies a trusted, local image ID.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import json
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from time import monotonic
from uuid import uuid4
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths

_DOCKER = Path("/usr/bin/docker")
_DAEMON = ("--host", "unix:///var/run/docker.sock")
_MIB = 1024 * 1024
_MAX_FILES = 5_000
_MAX_TREE_DEPTH = 64
_MAX_INPUT_BYTES = 512 * _MIB
_MAX_ENTRYPOINT_BYTES = 2 * _MIB
_CONTROL_TIMEOUT = 10
_JOB_LABEL = "org.ingot.isolated-job"
_PYTHON = PurePosixPath("/usr/bin/python3")
_SANDBOX_JOB = PurePosixPath("/job")


class IsolatedJobError(ValueError):
    """The request cannot be run or safely published by the isolated worker."""


@dataclass(frozen=True, slots=True)
class JobLimits:
    wall_seconds: int = 120
    cpu_seconds: int = 90
    memory_mib: int = 2048
    file_mib: int = 64

    def __post_init__(self) -> None:
        for name, upper in (
            ("wall_seconds", 900), ("cpu_seconds", 900),
            ("memory_mib", 16_384), ("file_mib", 1024),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise IsolatedJobError(f"{name} must be in [1, {upper}]")


def _relative(value: str, name: str) -> PurePosixPath:
    p = PurePosixPath(value)
    if (not p.parts or p.is_absolute() or ".." in p.parts or
            any(c in value for c in ("\\", "\x00", ":"))):
        raise IsolatedJobError(f"{name} must be a relative path within the job")
    return p



def _launch_relative(value: str) -> PurePosixPath:
    if value == ".":
        return PurePosixPath(".")
    return _relative(value, "ORE launch directory")


def _check_setup_path(value: str, launch: PurePosixPath) -> None:
    """Allow relative shared inputs, but not even lexical escape from the snapshot."""
    path = PurePosixPath(value)
    if path.is_absolute() or any(c in value for c in ("\\", "\x00", ":")):
        raise IsolatedJobError("isolated Setup paths must be relative to the launch directory")
    depth = len(launch.parts)
    for part in path.parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                raise IsolatedJobError("isolated Setup paths may not escape the staged job")
        else:
            depth += 1


def _bind_launch(snapshot: Path, entry: PurePosixPath, launch: PurePosixPath,
                 output: PurePosixPath) -> None:
    working = snapshot / launch
    if not working.is_dir() or working.resolve() != working:
        raise IsolatedJobError("launch directory must be a real directory in the staged job")
    try:
        # Parse only bounded UTF-8 XML path metadata on the operator. DTD and
        # entity declarations are unnecessary for this scoped launcher.
        xml = (snapshot / entry).read_bytes().decode("utf-8-sig")
        if "\x00" in xml or re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", xml, re.IGNORECASE):
            raise IsolatedJobError("isolated Setup XML must not contain DTD or entity declarations")
        root = ET.fromstring(xml)
        for name in ("inputPath", "outputPath"):
            for node in root.findall(f"./Setup/Parameter[@name='{name}']"):
                _check_setup_path((node.text or "").strip(), launch)
        bound = OreRunPaths.bind(snapshot / entry, root, working_directory=working)
        if not bound.input_dir.is_relative_to(snapshot) or not bound.input_dir.is_dir():
            raise IsolatedJobError("Setup inputPath must resolve inside the staged job")
        if bound.publication_directory() != snapshot / output:
            raise IsolatedJobError("Setup outputPath differs from the selected writable mount")
    except (ET.ParseError, OSError, ValueError) as exc:
        if isinstance(exc, IsolatedJobError):
            raise
        raise IsolatedJobError(f"invalid isolated launch binding: {exc}") from exc


def _directory(value: Path, name: str) -> Path:
    try:
        original = value.absolute()
        resolved = original.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise IsolatedJobError(f"{name} is unavailable") from exc
    if original != resolved or not resolved.is_dir() or resolved == Path(resolved.anchor):
        raise IsolatedJobError(f"{name} must be a real directory without redirects")
    return resolved


def _within(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _check_tree(root: Path, *, max_files: int, max_bytes: int) -> None:
    count = total = 0
    pending = [root]
    while pending:
        for p in pending.pop().iterdir():
            count += 1
            if count > max_files:
                raise IsolatedJobError("job tree has too many entries")
            info = p.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(p)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                total += info.st_size
                if total > max_bytes:
                    raise IsolatedJobError("job tree exceeds its byte budget")
            else:
                raise IsolatedJobError("job tree may contain only regular files and directories")


def _bind(src: Path, dest: PurePosixPath, *, readonly: bool = False) -> str:
    if any(c in str(src) + str(dest) for c in (",", '"', "\r", "\n")):
        raise IsolatedJobError("mount paths contain unsupported characters")
    return f"type=bind,source={src},destination={dest},bind-recursive=disabled" + (",readonly" if readonly else "")


def _command(
    image: str, name: str, job: Path, staging: Path, entrypoint: PurePosixPath,
    output: PurePosixPath, launch: PurePosixPath, limits: JobLimits,
) -> list[str]:
    return [
        str(_DOCKER), *_DAEMON, "create", "--name", name, "--label", f"{_JOB_LABEL}={name}", "--pull", "never",
        "--network", "none", "--read-only", "--cap-drop", "ALL", "--no-healthcheck",
        "--security-opt", "no-new-privileges=true", "--pids-limit", "64",
        "--memory", f"{limits.memory_mib}m", "--memory-swap", f"{limits.memory_mib}m",
        "--cpus", "1", "--ulimit", f"cpu={limits.cpu_seconds}:{limits.cpu_seconds}",
        "--ulimit", f"fsize={limits.file_mib * _MIB}:{limits.file_mib * _MIB}",
        "--ulimit", "nofile=256:256", "--ulimit", "core=0:0",
        "--user", f"{os.geteuid()}:{os.getegid()}", "--log-driver", "none",
        "--env", "HOME=/tmp", "--env", "OPENBLAS_NUM_THREADS=1",
        "--env", "OMP_NUM_THREADS=1", "--env", "MKL_NUM_THREADS=1",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
        "--mount", _bind(job, _SANDBOX_JOB, readonly=True),
        "--mount", _bind(staging, _SANDBOX_JOB / output),
        "--workdir", str(_SANDBOX_JOB / launch), "--entrypoint", str(_PYTHON),
        image, "-I", "-B", "-m", "ingot", str(_SANDBOX_JOB / entrypoint),
    ]


def _docker(*args: str, timeout: float = _CONTROL_TIMEOUT):
    return subprocess.run([str(_DOCKER), *_DAEMON, *args], check=False,
                          timeout=timeout, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          close_fds=True, env={}, text=True)


def _check_image(image: str) -> None:
    try:
        result = _docker("image", "inspect", "--format", "{{json .Config.Volumes}}", image)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IsolatedJobError("trusted runtime image inspection failed") from exc
    try:
        volumes = json.loads(result.stdout)
    except (TypeError, ValueError) as exc:
        raise IsolatedJobError("trusted runtime image inspection failed") from exc
    if result.returncode or volumes not in (None, {}):
        raise IsolatedJobError("trusted runtime must not declare anonymous writable volumes")


def _cleanup_container(name: str, container_id: str | None) -> bool:
    """Confirm a known, synchronously created container cannot start again.

    A create with no confirmed ID is always uncertain, even if no label is
    visible yet: the daemon may still be processing it after CLI cancellation.
    """
    try:
        _docker("rm", "--force", container_id or name)
        receipt = _docker("ps", "--all", "--quiet", "--no-trunc",
                          "--filter", f"label={_JOB_LABEL}={name}")
        if container_id is None or receipt.returncode or receipt.stdout.strip():
            return False
        by_id = _docker("ps", "--all", "--quiet", "--no-trunc",
                        "--filter", f"id={container_id}")
        return by_id.returncode == 0 and not by_id.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return False


def _snapshot_tree(source: Path, destination: Path) -> None:
    """Copy a private, operator-owned regular tree using descriptor-relative opens.

    The snapshot rather than the incoming job is mounted. Different UID writers
    must not access the staged tree; a privileged/operator writer is trusted.
    Growth is bounded while copying and metadata changes are refused.
    """
    total = count = 0
    uid = os.geteuid()
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    def trusted(info):
        if info.st_uid != uid or info.st_mode & 0o022:
            raise IsolatedJobError("staged source must be operator-owned and not shared-writable")
    def stamp(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_uid,
                info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    def copy_dir(fd, target, device, depth=0):
        nonlocal total, count
        if depth > _MAX_TREE_DEPTH:
            raise IsolatedJobError("staged source tree exceeds depth budget")
        before = os.fstat(fd)
        trusted(before)
        if before.st_dev != device:
            raise IsolatedJobError("staged source may not cross filesystem mounts")
        with os.scandir(fd) as entries:
            for entry in entries:
                count += 1
                if count > _MAX_FILES:
                    raise IsolatedJobError("job tree has too many entries")
                info = entry.stat(follow_symlinks=False)
                trusted(info)
                if stat.S_ISDIR(info.st_mode):
                    out = target / entry.name
                    out.mkdir(mode=0o700)
                    child = os.open(entry.name, flags, dir_fd=fd)
                    try:
                        if stamp(info) != stamp(os.fstat(child)):
                            raise IsolatedJobError("staged directory changed during snapshot")
                        copy_dir(child, out, device, depth + 1)
                    finally:
                        os.close(child)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_dev == device:
                    child = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                    with os.fdopen(child, "rb") as stream:
                        if stamp(info) != stamp(os.fstat(stream.fileno())):
                            raise IsolatedJobError("staged file changed during snapshot")
                        with (target / entry.name).open("xb") as output:
                            size = 0
                            while block := stream.read(_MIB):
                                size += len(block)
                                total += len(block)
                                if total > _MAX_INPUT_BYTES:
                                    raise IsolatedJobError("job tree exceeds its byte budget")
                                output.write(block)
                        if size != info.st_size or stamp(info) != stamp(os.fstat(stream.fileno())):
                            raise IsolatedJobError("staged file changed during snapshot")
                else:
                    raise IsolatedJobError("job tree may contain only regular files and directories")
        if stamp(before) != stamp(os.fstat(fd)):
            raise IsolatedJobError("staged directory changed during snapshot")
    destination.mkdir(mode=0o700)
    fd = os.open(source, flags)
    try:
        copy_dir(fd, destination, os.fstat(fd).st_dev)
    finally:
        os.close(fd)


def _publish_noreplace(stage: Path, dest: Path) -> None:
    # Linux renameat2 gives atomic directory publication without overwriting a
    # concurrently created empty destination. Fail closed on other filesystems.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise IsolatedJobError("atomic no-overwrite publication requires Linux renameat2")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(dest), 1):
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise IsolatedJobError("publication destination changed during the job")
        raise IsolatedJobError(f"atomic no-overwrite publication failed: {os.strerror(error)}")


def run_isolated_job(
    *, runtime_image: str, job_root: Path, entrypoint: str, output_relative: str,
    publish_to: Path, launch_relative: str = ".", limits: JobLimits = JobLimits(),
) -> Path:
    """Run a staged job or fail closed; do not expose partial outputs."""
    if sys.platform != "linux" or not _DOCKER.is_file() or os.geteuid() == 0:
        raise IsolatedJobError("isolated jobs require a non-root Linux operator and local Docker")
    if not isinstance(runtime_image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", runtime_image):
        raise IsolatedJobError("runtime image must be a trusted, locally loaded image ID")
    job = _directory(job_root, "job root")
    parent = _directory(publish_to.parent, "publication parent")
    dest = parent / publish_to.name
    if dest.exists() or dest.is_symlink() or publish_to.name in ("", ".", ".."):
        raise IsolatedJobError("publication destination must be new")
    if _within(job, parent):
        raise IsolatedJobError("staging inputs and publication parent must be disjoint")
    parent_stat = parent.stat()
    if parent_stat.st_uid != os.geteuid() or parent_stat.st_mode & 0o022:
        raise IsolatedJobError("publication parent must be operator-owned and not shared-writable")
    entry = _relative(entrypoint, "ORE entrypoint")
    out = _relative(output_relative, "ORE output path")
    launch = _launch_relative(launch_relative)
    if launch.is_relative_to(out):
        raise IsolatedJobError("launch directory may not be inside the write mount")
    if entry.is_relative_to(out):
        raise IsolatedJobError("entrypoint may not be inside the write mount")
    # Keep the incoming name out of all container mounts. This private
    # worktree survives if the daemon's lifecycle cannot be confirmed.
    work = Path(tempfile.mkdtemp(prefix=".ingot-job-", dir=parent))
    quarantine = False
    name = f"ingot-ore-{uuid4().hex}"
    container_id = None
    published = False
    try:
        snapshot = work / "input"
        _snapshot_tree(job, snapshot)
        selected = snapshot / entry
        if (selected.suffix.lower() != ".xml" or not selected.is_file() or
                selected.stat().st_size > _MAX_ENTRYPOINT_BYTES):
            raise IsolatedJobError("entrypoint must be a bounded XML file in the staged job")
        work_out = snapshot / out
        if not work_out.is_dir() or any(work_out.iterdir()):
            raise IsolatedJobError("the ORE outputPath must name an empty directory in the staged job")
        _bind_launch(snapshot, entry, launch, out)
        stage = work / "results"
        stage.mkdir(mode=0o700)
        _check_image(runtime_image)
        command = _command(runtime_image, name, snapshot, stage, entry, out, launch, limits)
        # Once create is attempted, only a definitive ID and confirmed absence
        # may release the staging files. In-flight create cannot be disproved.
        quarantine = True
        receipt_path = work / "quarantine.json"
        receipt_path.write_text(json.dumps({"job_label": name, "container_id": None,
                                            "reason": "create pending"}) + "\n")
        started = monotonic()
        try:
            created = subprocess.run(command, check=False, timeout=limits.wall_seconds,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, close_fds=True, env={}, text=True)
            candidate = created.stdout.strip()
            if created.returncode or not re.fullmatch(r"[0-9a-f]{64}", candidate):
                raise IsolatedJobError("worker creation was not confirmed")
            container_id = candidate
            receipt_path.write_text(json.dumps({"job_label": name, "container_id": container_id,
                                                "reason": "worker pending cleanup"}) + "\n")
            remaining = limits.wall_seconds - (monotonic() - started)
            if remaining <= 0:
                raise IsolatedJobError("isolated job exceeded its wall-clock budget")
            done = subprocess.run([str(_DOCKER), *_DAEMON, "start", "--attach", container_id],
                                  check=False, timeout=remaining, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  close_fds=True, env={})
            if done.returncode:
                raise IsolatedJobError(f"isolated worker exited {done.returncode}; nothing published")
            exited = _docker("container", "inspect", "--format", "{{json .State}}", container_id)
            try:
                state = json.loads(exited.stdout)
            except (TypeError, ValueError) as exc:
                raise IsolatedJobError("worker exit state not confirmed") from exc
            if (exited.returncode or not isinstance(state, dict) or
                    state.get("Status") != "exited" or state.get("Running") is not False
                    or state.get("ExitCode") != 0):
                raise IsolatedJobError("worker exit state not confirmed")
        except subprocess.TimeoutExpired as exc:
            raise IsolatedJobError("isolated job exceeded its wall-clock budget") from exc
        except OSError as exc:
            raise IsolatedJobError("isolated worker could not start") from exc
        finally:
            quarantine = not _cleanup_container(name, container_id)
            if quarantine:
                # The private retained tree and unique label allow an operator
                # to reconcile after daemon failure. Never publish this result.
                receipt_path.write_text(json.dumps({
                    "job_label": name, "container_id": container_id,
                    "reason": "container lifecycle not confirmed"}) + "\n")
                raise IsolatedJobError(f"container cleanup uncertain; quarantined {work.name} ({name})")
        _check_tree(stage, max_files=_MAX_FILES, max_bytes=_MAX_INPUT_BYTES)
        if not any(stage.iterdir()):
            raise IsolatedJobError("isolated worker produced no reports")
        _publish_noreplace(stage, dest)
        published = True
    finally:
        if not quarantine:
            try:
                shutil.rmtree(work)
            except OSError as exc:
                # Publication may already be complete. Do not turn a successful
                # atomic publication into a misleading job-failed response.
                try:
                    (work / "quarantine.json").write_text(json.dumps({
                        "job_label": name, "container_id": container_id,
                        "container_absent": True, "published": published,
                        "reason": "workspace cleanup failed"}) + "\n")
                except OSError:
                    pass
                print(f"isolated workspace cleanup incomplete; retained {work.name}: {exc}", file=sys.stderr)

    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-image", required=True)
    parser.add_argument("--job-root", required=True, type=Path)
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--launch-relative", default=".",
                        help="ORE process launch directory relative to job root (default: .)")
    parser.add_argument("--output-relative", required=True)
    parser.add_argument("--publish-to", required=True, type=Path)
    parser.add_argument("--wall-seconds", type=int, default=120)
    parser.add_argument("--cpu-seconds", type=int, default=90)
    parser.add_argument("--memory-mib", type=int, default=2048)
    parser.add_argument("--file-mib", type=int, default=64)
    args = vars(parser.parse_args())
    try:
        args["limits"] = JobLimits(*(args.pop(k) for k in (
            "wall_seconds", "cpu_seconds", "memory_mib", "file_mib")))
        destination = run_isolated_job(**args)
    except (IsolatedJobError, OSError) as exc:
        print(f"isolated job refused: {exc}", file=sys.stderr)
        return 1
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
