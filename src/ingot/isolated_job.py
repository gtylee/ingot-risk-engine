"""Optional Linux runner for operator-staged ORE jobs.

This is a separate entry point so ordinary local CLI and Python API semantics
remain unchanged. The operator supplies a trusted, dedicated runtime root.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile

_BWRAP = Path("/usr/bin/bwrap")
_PRLIMIT = Path("/usr/bin/prlimit")
_MIB = 1024 * 1024
_MAX_FILES = 5_000
_MAX_INPUT_BYTES = 512 * _MIB
_MAX_ENTRYPOINT_BYTES = 2 * _MIB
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


def _command(
    runtime: Path, job: Path, staging: Path, entrypoint: PurePosixPath,
    output: PurePosixPath, limits: JobLimits,
) -> list[str]:
    return [
        str(_PRLIMIT), f"--as={limits.memory_mib * _MIB}",
        f"--cpu={limits.cpu_seconds}", f"--fsize={limits.file_mib * _MIB}",
        "--nofile=256", "--core=0", "--", str(_BWRAP),
        "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "MKL_NUM_THREADS", "1",
        "--ro-bind", str(runtime), "/",
        "--dev", "/dev", "--proc", "/proc",
        "--size", str(64 * _MIB), "--tmpfs", "/tmp",
        "--ro-bind", str(job), str(_SANDBOX_JOB),
        "--bind", str(staging), str(_SANDBOX_JOB / output),
        "--chdir", str(_SANDBOX_JOB),
        "--", str(_PYTHON), "-I", "-B", "-m", "ingot",
        str(_SANDBOX_JOB / entrypoint),
    ]


def run_isolated_job(
    *, runtime_root: Path, job_root: Path, entrypoint: str, output_relative: str,
    publish_to: Path, limits: JobLimits = JobLimits(),
) -> Path:
    """Run a staged job or fail closed; do not expose partial outputs."""
    if sys.platform != "linux" or not (_BWRAP.is_file() and _PRLIMIT.is_file()):
        raise IsolatedJobError("isolated jobs require Linux, bubblewrap and prlimit")
    runtime = _directory(runtime_root, "runtime root")
    job = _directory(job_root, "job root")
    parent = _directory(publish_to.parent, "publication parent")
    dest = parent / publish_to.name
    if dest.exists() or dest.is_symlink() or publish_to.name in ("", ".", ".."):
        raise IsolatedJobError("publication destination must be new")
    if _within(runtime, job) or _within(runtime, parent) or _within(job, parent):
        raise IsolatedJobError("runtime, staging inputs and publication parent must be disjoint")
    parent_stat = parent.stat()
    if parent_stat.st_uid != os.geteuid() or parent_stat.st_mode & 0o022:
        raise IsolatedJobError("publication parent must be operator-owned and not shared-writable")
    if not (runtime / str(_PYTHON).lstrip("/")).is_file():
        raise IsolatedJobError("runtime must contain its installed Python")
    if not all((runtime / name).is_dir() and not (runtime / name).is_symlink()
               for name in ("job", "dev", "proc", "tmp")):
        raise IsolatedJobError("runtime is missing isolation mountpoints")
    entry = _relative(entrypoint, "ORE entrypoint")
    out = _relative(output_relative, "ORE output path")
    if entry.is_relative_to(out):
        raise IsolatedJobError("entrypoint may not be inside the write mount")
    _check_tree(job, max_files=_MAX_FILES, max_bytes=_MAX_INPUT_BYTES)
    selected = job / entry
    if (selected.suffix.lower() != ".xml" or not selected.is_file() or
            selected.stat().st_size > _MAX_ENTRYPOINT_BYTES):
        raise IsolatedJobError("entrypoint must be a bounded XML file in the staged job")
    work_out = job / out
    if not work_out.is_dir() or any(work_out.iterdir()):
        raise IsolatedJobError("the ORE outputPath must name an empty directory in the staged job")
    with tempfile.TemporaryDirectory(prefix=".ingot-job-", dir=parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir(mode=0o700)
        command = _command(runtime, job, stage, entry, out, limits)
        try:
            done = subprocess.run(command, check=False, timeout=limits.wall_seconds,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, close_fds=True, env={})
        except subprocess.TimeoutExpired as exc:
            raise IsolatedJobError("isolated job exceeded its wall-clock budget") from exc
        except OSError as exc:
            raise IsolatedJobError("isolated worker could not start") from exc
        if done.returncode:
            raise IsolatedJobError(f"isolated worker exited {done.returncode}; nothing published")
        _check_tree(stage, max_files=_MAX_FILES, max_bytes=_MAX_INPUT_BYTES)
        if not any(stage.iterdir()):
            raise IsolatedJobError("isolated worker produced no reports")
        if dest.exists() or dest.is_symlink():
            raise IsolatedJobError("publication destination changed during the job")
        stage.rename(dest)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--job-root", required=True, type=Path)
    parser.add_argument("--entrypoint", required=True)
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
