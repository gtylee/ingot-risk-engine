"""Opt-in raw BFRR ordinary-CLI parity against independent native receipts."""

from datetime import date
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import QuantLib as ql


@pytest.mark.skipif(
    not (os.environ.get("INGOT_BFRR_RAW_INPUT") and os.environ.get("INGOT_BFRR_NATIVE_OUTPUT")),
    reason="set raw BFRR Input and independently generated native Output directories",
)
def test_raw_bfrr_selected_discount_roles_and_public_cli(tmp_path):
    """No native output is available to the candidate market or CLI."""
    from ingot.adapters.ore_exposure_market import assemble_exposure_market

    raw = Path(os.environ["INGOT_BFRR_RAW_INPUT"])
    native = Path(os.environ["INGOT_BFRR_NATIVE_OUTPUT"])
    case = tmp_path / "candidate"
    shutil.copytree(raw, case / "Input")
    entry = case / "Input" / "ore.xml"
    before = {p.name: sha256(p.read_bytes()).hexdigest() for p in (case / "Input").iterdir()
              if p.is_file()}
    assembly = assemble_exposure_market(entry)
    assert assembly.roles["pricing"].selector.objects["DiscountingCurves"].values["USD"] == (
        "Yield/USD/USD-IN-EUR")
    with (native / "todaysmarketcalibration.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for reference in ("Yield/USD/USD-IN-EUR", "Yield/EUR/EUR-IN-USD"):
        curve = assembly.available_curves[reference]
        assert assembly.curve_quote_evidence[reference][1] < 1e-8
        expected = [r for r in rows if r["MarketObjectId"] == reference.rsplit("/", 1)[-1]
                    and r["ResultId"] == "discountFactor"]
        assert len(expected) == len(curve.dates()) - 1 == 37
        for row in expected:
            pillar = ql.Date.from_date(date.fromisoformat(row["ResultKey1"]))
            assert pillar in curve.dates()
            # Native calibration CSV stores discount factors to eight places.
            assert curve.discount(pillar) == pytest.approx(float(row["ResultValue"]), abs=5.1e-9, rel=0)

    env = dict(os.environ)
    # Keep native evidence available only to this comparison process; the
    # candidate CLI receives the copied raw input tree and no oracle path.
    env.pop("INGOT_BFRR_NATIVE_OUTPUT", None)
    env.pop("INGOT_BFRR_RAW_INPUT", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    run = subprocess.run([sys.executable, "-m", "ingot", str(entry)], cwd=case,
                         env=env, capture_output=True, text=True, check=False)
    output = case / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["error"] is None, run.stdout + run.stderr
    assert set(manifest["computed_report_files"]) >= {"npv.csv", "additional_results.csv"}
    # This raw fixture also requests simulation and portfolio details.
    # Preserve the fail-closed manifest; the native run does not complete XVA.
    assert run.returncode != 0 and not manifest["complete"]
    status = {r["analytic"]: r["status"] for r in manifest["artifacts"] if r["requested"]}
    assert status["npv"] == "COMPLETE"
    assert status["simulation"] == status["portfolioDetails"] == "UNSUPPORTED"
    with (native / "npv.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    with (output / "npv.csv").open() as stream:
        actual = list(csv.DictReader(stream))
    assert len(expected) == len(actual) == 2
    for observed, target in zip(actual, expected):
        assert observed.keys() == target.keys()
        for key in target:
            if key in {"NPV", "NPV(Base)"}:
                assert float(observed[key]) == pytest.approx(float(target[key]), abs=1e-4, rel=0)
            else:
                assert observed[key] == target[key]
    after = {p.name: sha256(p.read_bytes()).hexdigest() for p in (case / "Input").iterdir()
             if p.is_file()}
    assert before == after
