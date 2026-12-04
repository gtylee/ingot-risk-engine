"""Opt-in clean-room integration against an installed native ORE executable."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="set INGOT_NATIVE_ORACLE=1 to run fresh native/INGOT oracle comparison")
def test_clean_room_native_oracle():
    script = ROOT / "scripts/compare_native.py"
    fixture = ROOT / "tests/fixtures/minimal_eur_swap"
    ore = os.environ.get("INGOT_ORE_EXECUTABLE")
    command = [sys.executable, str(script), "--fixture", str(fixture)]
    if ore:
        command += ["--native-ore", ore]
    subprocess.run(command, cwd=ROOT, check=True)
