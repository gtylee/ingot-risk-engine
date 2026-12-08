#!/usr/bin/env python3
"""Stage hash-verified public ORE inputs and separate recorded references.

The historical local ORE/PythonORE development commits are not public
upstream refs. The verified upstream ancestor supplies the raw fixtures.
The sole default-market MinimalSetup variant is reconstructed byte-for-byte
from that upstream entrypoint and checked against its historical digest.
Checked-in reference reports are staged outside the raw-input trees.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests/fixtures/ore_source_manifest.json"


def _hashes(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def _extract_verified_archive(ore_repo: Path, pin: str, paths: list[str],
                              expected: dict[str, str], destination: Path) -> None:
    archive = subprocess.check_output(
        ["git", "-C", str(ore_repo), "archive", pin, *paths])
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=BytesIO(archive), mode="r:") as tar:
        # Only committed, manifest-listed regular files are accepted.
        for member in tar:
            if member.isfile():
                if member.name not in expected:
                    raise ValueError(f"unexpected ORE archive file {member.name}")
                target = destination / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
            elif not member.isdir():
                raise ValueError(f"unsupported ORE archive member {member.name}")
    if _hashes(destination) != expected:
        raise ValueError("pinned public ORE archive differs from the committed manifest")


def stage(ore_repo: Path, output: Path) -> None:
    manifest = json.loads(MANIFEST.read_text())
    pin = manifest["public_commit"]
    expected = manifest["files_sha256"]
    recorded = manifest["recorded_files_sha256"]
    output = output.resolve()
    if output.exists():
        raise ValueError(f"test source directory already exists: {output}; choose a fresh destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ingot-test-source-", dir=output.parent) as tmp:
        staged = Path(tmp) / "source"
        native = staged / "native"
        _extract_verified_archive(ore_repo, pin, manifest["archive_paths"], expected, native)
        _extract_verified_archive(ore_repo, pin, manifest["recorded_archive_paths"],
                                  recorded, staged / "recorded")
        # All shared raw examples are identical to the source used by the
        # overlapping PythonORE tests, except this explicit market selector.
        variant = staged / "pythonore"
        shutil.copytree(native / "Examples", variant / "Examples")
        entrypoint = variant / "Examples/MinimalSetup/Input/ore.xml"
        source = entrypoint.read_bytes()
        if source.count(b">libor</Parameter>") != 4:
            raise ValueError("native MinimalSetup source no longer has four libor selectors")
        default_market = source.replace(b">libor</Parameter>", b">default</Parameter>")
        if sha256(default_market).hexdigest() != manifest["minimal_setup_default_market_sha256"]:
            raise ValueError("reconstructed MinimalSetup source differs from its historical digest")
        entrypoint.write_bytes(default_market)
        (staged / "source-receipt.json").write_text(json.dumps({
            "public_commit": pin,
            "manifest_sha256": sha256(MANIFEST.read_bytes()).hexdigest(),
            "native_file_count": len(expected),
            "recorded_file_count": len(recorded),
            "minimal_setup_default_market_sha256": sha256(default_market).hexdigest(),
        }, indent=2) + "\n")
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-repo", type=Path, required=True,
                        help="public ORE checkout containing the pinned ancestor")
    parser.add_argument("--output", type=Path, default=ROOT / ".test-sources")
    args = parser.parse_args()
    stage(args.ore_repo, args.output)
    print(f"Verified ORE test sources: {args.output.resolve()}")


if __name__ == "__main__":
    main()
