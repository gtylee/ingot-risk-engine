"""Run Linux container acceptance using only the repo's public EUR swap."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from ingot.isolated_job import run_isolated_job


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
    (root / "usr/bin/python3").symlink_to(executable)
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
        shutil.copytree(fixture, staged / "Input")
        (staged / "Shared").mkdir()
        market = "market_20160205_flat.txt"
        (staged / "Input" / market).rename(staged / "Shared" / market)
        xml = staged / "Input/ore.xml"
        source = xml.read_text()
        assert source.count(f">{market}<") == 1
        xml.write_text(source.replace(f">{market}<", f">../Shared/{market}<"))
        (staged / "Output").mkdir()
        shutil.copytree(staged, oracle)
        subprocess.run([sys.executable, "-I", "-m", "ingot", str(oracle / "Input/ore.xml")],
                       check=True, timeout=90)
        image = import_ci_image(runtime, work)
        try:
            actual = run_isolated_job(runtime_image=image, job_root=staged, entrypoint="Input/ore.xml",
                                      output_relative="Output", publish_to=pub / "eur-swap")
            for report in ("npv.csv", "flows.csv"):
                assert (actual / report).is_file()
                assert (actual / report).read_bytes() == (oracle / "Output" / report).read_bytes(), report
            assert not list((staged / "Output").iterdir())
        finally:
            subprocess.run(["docker", "image", "rm", image], check=False)
        print("Installed isolated ORE run matched both pricing reports byte-for-byte.")


if __name__ == "__main__":
    main()
