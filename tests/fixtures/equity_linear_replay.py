"""Raw fixture staging and fresh public CLI execution for equity replay tests."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "tests/fixtures/ore_equity_linear"
GOLDEN = ROOT / "tests/oracle_records/equity_linear"


def stage_equity_case(case: Path, *, overlay: str | None = None) -> None:
    shutil.copytree(INPUT / "Input", case / "Input")
    if overlay is not None:
        for file in (INPUT / overlay).iterdir():
            shutil.copyfile(file, case / "Input" / file.name)
    assert not (case / "Output").exists()
    assert not (case / "ExpectedOutput").exists()


def run_ingot_equity_case(case: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ingot", "Input/ore.xml"], cwd=case,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, check=False, timeout=30)
