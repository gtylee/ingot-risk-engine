"""Opt-in clean-room integration against an installed native ORE executable."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="set INGOT_NATIVE_ORACLE=1 to run fresh native/INGOT oracle comparison")
@pytest.mark.parametrize("fixture_name", [
    "minimal_eur_swap",
    "multi_swap",
    "fx_gbp_usd",
    "eur_ois_bootstrap",
    "gbp_usd_ois_bootstrap",
    "eur_cap_floor",
])
def test_clean_room_native_oracle(fixture_name):
    script = ROOT / "scripts/compare_native.py"
    fixture = ROOT / "tests/fixtures" / fixture_name
    ore = os.environ.get("INGOT_ORE_EXECUTABLE")
    command = [sys.executable, str(script), "--fixture", str(fixture)]
    command += ["--provenance-output", str(ROOT / "tests/oracle_records" / f"{fixture_name}.json")]
    if ore:
        command += ["--native-ore", ore]
    subprocess.run(command, cwd=ROOT, check=True)
