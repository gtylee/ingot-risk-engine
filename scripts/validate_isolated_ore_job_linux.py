"""Run Linux container acceptance using only the repo's public EUR swap."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from ingot.isolated_job import JobLimits, IsolatedJobError, _publish_noreplace, run_isolated_job


def _inside(root: Path, absolute: Path) -> Path:
    return root / absolute.relative_to("/")


def build_ci_runtime(root: Path) -> None:
    """Copy the fresh CI interpreter and its trusted libraries, never the host root."""
    prefix = Path(sys.prefix).resolve()
    if not prefix.is_relative_to("/opt/hostedtoolcache/Python"):
        raise RuntimeError("expected the dedicated GitHub Actions Python installation")
    for d in ("job", "dev", "proc", "tmp", "usr/bin"):
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copytree(prefix, _inside(root, prefix), symlinks=False)
    executable = Path(sys.executable).resolve()
    # A trusted CI-only entrypoint wrapper exercises real isolation controls
    # and a deterministic timeout. Ordinary jobs exec the installed wheel.
    wrapper = root / "usr/bin/python3"
    wrapper.write_text(f"#!{executable}\n" + """import os, sys, time
from pathlib import Path
if Path('Input/probe-mode').is_file():
    mode = Path('Input/probe-mode').read_text()
    if mode == 'timeout':
        time.sleep(60)
        raise SystemExit(80)
    assert mode == 'isolation'
    assert os.geteuid() != 0
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    assert int(status['CapEff'].strip(), 16) == 0
    assert status['NoNewPrivs'].strip() == '1'
    assert not any(line.split()[1] == '00000000' for line in Path('/proc/net/route').read_text().splitlines()[1:])
    assert {line.split(':', 1)[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]} == {'lo'}
    mounts = {fields[4]: fields[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines() if (fields := line.split())}
    assert 'ro' in mounts['/'] and 'ro' in mounts['/job'] and 'rw' in mounts[str(Path.cwd() / 'Output')]
    host_canary = Path('Input/host-canary-path').read_text()
    assert not Path(host_canary).exists()
    for target in ('Input/probe-write', '/probe-write'):
        try:
            Path(target).write_text('should not succeed')
        except OSError:
            pass
        else:
            raise AssertionError('unexpected writable mount')
    Path('Output/probe.txt').write_text('isolation controls observed')
    raise SystemExit(0)
""" + f"os.execv({str(executable)!r}, [{str(executable)!r}, *sys.argv[1:]])\n")
    wrapper.chmod(0o755)
    libraries = set()
    binary_candidates = [executable]
    for candidate in prefix.rglob("*.so*"):
        if candidate.is_file():
            with candidate.open("rb") as header:
                if header.read(4) == b"\x7fELF":
                    binary_candidates.append(candidate)
    for binary in binary_candidates:
        receipt = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
        if receipt.returncode or "=> not found" in receipt.stdout:
            raise RuntimeError("CI runtime has unresolved dynamic libraries")
        for line in receipt.stdout.splitlines():
            location = line.split("=>", 1)[-1].strip().split(" ", 1)[0]
            if location.startswith("/"):
                libraries.add(Path(location))
    for path in libraries:
        dest = _inside(root, path)
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)


def import_ci_image(root: Path, work: Path) -> str:
    archive = work / "runtime.tar"
    subprocess.run(["tar", "-C", str(root), "-cf", str(archive), "."], check=True)
    return subprocess.check_output(["docker", "import", str(archive)], text=True).strip()


def main() -> None:
    if sys.platform != "linux" or os.geteuid() == 0:
        raise RuntimeError("run this acceptance as an unprivileged Linux user")
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/minimal_eur_swap/Input"
    with tempfile.TemporaryDirectory(prefix="ingot-namespace-ci-") as scratch:
        work = Path(scratch).resolve()
        runtime, staged, oracle, pub = (work / p for p in ("runtime", "staged", "oracle", "published"))
        pub.mkdir(mode=0o700)
        build_ci_runtime(runtime)
        case_relative = Path("Examples/Legacy/Example_51")
        case = staged / case_relative
        shutil.copytree(fixture, case / "Input")
        shared = staged / "Examples/Input"
        shared.mkdir()
        market = "market_20160205_flat.txt"
        (case / "Input" / market).rename(shared / market)
        # A decoy at the entrypoint/launch-local path would fail; successful
        # native output therefore requires binding the intended shared file.
        (case / "Input" / market).write_text("deliberate wrong market fixture\n")
        xml = case / "Input/ore.xml"
        source = xml.read_text()
        assert source.count(f">{market}<") == 1
        source = source.replace(f">{market}<", f">../../../Input/{market}<")
        xml.write_text(source)
        (case / "Output").mkdir()
        shutil.copytree(staged, oracle)
        oracle_case = oracle / case_relative
        subprocess.run([sys.executable, "-I", "-m", "ingot", str(oracle_case / "Input/ore.xml")],
                       cwd=oracle_case, check=True, timeout=90)
        image = import_ci_image(runtime, work)
        try:
            def containers():
                return subprocess.check_output(["docker", "ps", "--all", "--quiet", "--no-trunc",
                                                "--filter", "label=org.ingot.isolated-job"], text=True)
            before = containers()
            def run(name, limits=JobLimits()):
                return run_isolated_job(runtime_image=image, job_root=staged, entrypoint=str(case_relative / "Input/ore.xml"),
                                        launch_relative=str(case_relative),
                                        output_relative=str(case_relative / "Output"), publish_to=pub / name, limits=limits)
            def refused(name, limits=JobLimits(), expected="exited"):
                try:
                    run(name, limits)
                except IsolatedJobError as exc:
                    assert expected in str(exc), str(exc)
                else:
                    raise AssertionError("unexpected publication")
                assert not (pub / name).exists()
                assert not tuple(pub.glob(".ingot-job-*")), "unexpected cleanup quarantine"
                assert containers() == before
            actual = run("eur-swap")
            for report in ("npv.csv", "flows.csv"):
                assert (actual / report).is_file()
                assert (actual / report).read_bytes() == (oracle_case / "Output" / report).read_bytes(), report
            assert not list((case / "Output").iterdir())
            assert containers() == before
            # Host canary is synthetic and outside the staged tree.
            canary = work / "outside-host-canary"
            canary.write_text("private synthetic fixture")
            (case / "Input/host-canary-path").write_text(str(canary))
            marker = case / "Input/probe-mode"
            marker.write_text("isolation")
            assert (run("controls") / "probe.txt").read_text() == "isolation controls observed"
            assert not (case / "Input/probe-write").exists()
            assert canary.read_text() == "private synthetic fixture"
            marker.write_text("timeout")
            refused("timeout", JobLimits(wall_seconds=10), expected="wall-clock budget")
            marker.unlink()
            xml.write_text(source.replace('name="asofDate">2016-02-05', 'name="asofDate">invalid'))
            refused("invalid-source")
            # Exercise the actual host atomic no-replace primitive, not a mock.
            a, b = work / "publish-new", work / "publish-existing"
            a.mkdir()
            b.mkdir()
            try:
                _publish_noreplace(a, b)
            except IsolatedJobError as exc:
                assert "publication destination changed" in str(exc), str(exc)
            else:
                raise AssertionError("publication overwrote an existing destination")
            assert a.is_dir() and b.is_dir()
        finally:
            subprocess.run(["docker", "image", "rm", image], check=False)
        print("Installed isolated ORE run matched both pricing reports; actual isolation, timeout, refusal and no-overwrite probes passed.")


if __name__ == "__main__":
    main()
