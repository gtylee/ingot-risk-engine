"""Fresh native ORE raw-cube parity for a bounded compounded ON cap."""
from __future__ import annotations

import csv
import gzip
import os
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from tests.fixtures.test_source_roots import ORE_GIT_ROOT


pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")
ORE = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
    ORE_GIT_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ore"))).resolve()


def _configure_raw_tree(examples: Path) -> None:
    """Create the same direct EUR-EONIA cap inputs independently in both trees."""
    inputs = examples / "Input"
    exposure = examples / "Exposure" / "Input"
    expiries = ("6M", "1Y", "2Y", "3Y", "5Y")
    strikes = ("0.005", "0.015", "0.02", "0.025", "0.03", "0.04", "0.05")

    portfolio_path = exposure / "portfolio_capfloor.xml"
    tree = ET.parse(portfolio_path)
    portfolio = tree.getroot()
    trade = portfolio.find("Trade[@id='cap_01']")
    assert trade is not None
    for item in list(portfolio):
        if item is not trade:
            portfolio.remove(item)
    trade.set("id", "ON-EUR-Cap")
    leg = trade.find("./CapFloorData/LegData")
    assert leg is not None
    leg.find("./Currency").text = "EUR"
    leg.find("./DayCounter").text = "ACT/360"
    rules = leg.find("./ScheduleData/Rules")
    assert rules is not None
    rules.find("./StartDate").text = "20160208"
    rules.find("./EndDate").text = "20180208"
    rules.find("./Tenor").text = "6M"
    rules.find("./Calendar").text = "TARGET"
    floating = leg.find("./FloatingLegData")
    assert floating is not None
    floating.find("./Index").text = "EUR-EONIA"
    floating.find("./IsInArrears").text = "true"
    floating.find("./FixingDays").text = "0"
    trade.find("./CapFloorData/Caps/Cap").text = "0.025"
    tree.write(portfolio_path, encoding="utf-8", xml_declaration=True)

    curve_config = inputs / "curveconfig.xml"
    tree = ET.parse(curve_config)
    surface = next(node for node in tree.getroot().findall(
        "./CapFloorVolatilities/CapFloorVolatility")
        if node.findtext("./CurveId") == "EUR_CF_N")
    settings = {
        "InputType": "OptionletVolatilities",
        "InterpolateOn": "OptionletVolatilities",
        "TimeInterpolation": "LinearFlat",
        "StrikeInterpolation": "LinearFlat",
        "RateComputationPeriod": "6M",
        "SettlementDays": "0",
        "ONCapSettlementDays": "0",
        "Tenors": ",".join(expiries),
        "Strikes": ",".join(strikes),
        "IborIndex": "EUR-EONIA",
        "DayCounter": "Actual/365 (Fixed)",
        "Calendar": "TARGET",
        "BusinessDayConvention": "Following",
        "VolatilityType": "Normal",
        "OutputVolatilityType": "Normal",
        "IncludeAtm": "FALSE",
    }
    for name, value in settings.items():
        node = surface.find(name)
        if node is None:
            node = ET.SubElement(surface, name)
        node.text = value
    tree.write(curve_config, encoding="utf-8", xml_declaration=True)

    sim = exposure / "simulation.xml"
    tree = ET.parse(sim)
    tree.getroot().find("./Parameters/Samples").text = "4"
    tree.write(sim, encoding="utf-8", xml_declaration=True)

    # ORE's CapFloor builder routes overnight products through this coupon pricer.
    engine_path = inputs / "pricingengine.xml"
    tree = ET.parse(engine_path)
    engines = tree.getroot()
    if engines.find("Product[@type='CapFlooredOvernightIndexedCouponLeg']") is None:
        product = ET.SubElement(engines, "Product",
                                type="CapFlooredOvernightIndexedCouponLeg")
        ET.SubElement(product, "Model").text = "BlackOrBachelier"
        ET.SubElement(product, "ModelParameters")
        ET.SubElement(product, "Engine").text = "BlackOvernightIndexedCouponPricer"
        parameters = ET.SubElement(product, "EngineParameters")
        ET.SubElement(parameters, "Parameter", name="SensitivityTemplate").text = "IR_Analytical"
    tree.write(engine_path, encoding="utf-8", xml_declaration=True)

    market_data = inputs / "market_20160205.txt"
    quotes = [f"20160205 CAPFLOOR/RATE_NVOL/EUR/{expiry}/1D/0/0/{strike} 0.007"
              for expiry in expiries for strike in strikes]
    market_data.write_text(market_data.read_text().rstrip() + "\n" + "\n".join(quotes) + "\n")


def _source_hash(examples: Path) -> dict[str, str]:
    roots = (examples / "Input", examples / "Exposure" / "Input")
    return {
        path.relative_to(examples).as_posix(): sha256(path.read_bytes()).hexdigest()
        for root in roots for path in root.rglob("*") if path.is_file()
    }


def _read_native_scenarios(path: Path) -> dict[tuple[int, int, int], float]:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        lines = gzip.decompress(raw).decode().splitlines()
    else:
        lines = raw.decode().splitlines()
    return {
        (int(date_index), int(sample), int(key)): float(value)
        for date_index, sample, key, value in csv.reader(
            line for line in lines if line and not line.startswith("#"))
    }


def test_native_overnight_capfloor_raw_and_deflated_cube_parity(tmp_path):
    source = ORE_GIT_ROOT / "Examples"
    executable = ORE
    if not executable.is_file() or not (source / "Exposure" / "Input").is_dir():
        pytest.skip("pinned ORE source inputs or executable are unavailable")

    roots = {}
    for role in ("native", "candidate"):
        examples = tmp_path / role / "Examples"
        examples.mkdir(parents=True)
        shutil.copytree(source / "Input", examples / "Input")
        shutil.copytree(source / "Exposure" / "Input", examples / "Exposure" / "Input")
        _configure_raw_tree(examples)
        roots[role] = examples
    assert _source_hash(roots["native"]) == _source_hash(roots["candidate"])

    native_case = roots["native"] / "Exposure"
    subprocess.run([str(executable), "Input/ore_capfloor.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=180)
    assert _source_hash(roots["native"]) == _source_hash(roots["candidate"])

    # Candidate execution sees only its raw input copy; ORE outputs remain isolated.
    from ingot.adapters.product_inputs.exposure_capfloor_terms import (
        compile_exposure_capfloor_partition,
    )
    from ingot.adapters.scenario_inputs.exposure_capfloor_partition_marks import (
        price_exposure_capfloor_partition,
    )
    from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
        build_exposure_linear_calibrated_run,
    )

    entrypoint = roots["candidate"] / "Exposure" / "Input" / "ore_capfloor.xml"
    run = build_exposure_linear_calibrated_run(entrypoint, path_count=4)
    partition = compile_exposure_capfloor_partition(run.assembly, ("ON-EUR-Cap",))
    marks = price_exposure_capfloor_partition(run, partition)["ON-EUR-Cap"]
    market = run.calibrated_run.pricing_market
    dates = market.paths.grid.calendar_dates
    numeraires = np.asarray(market.paths.numeraires["EUR"])
    deflated = np.vstack([market.deflate(marks[row], day)
                          for row, day in enumerate(dates)])

    native_output = native_case / "Output" / "capfloor"
    with (native_output / "rawcube.csv").open() as stream:
        raw_rows = list(csv.DictReader(stream))
    assert len(raw_rows) == 1 + (len(dates) - 1) * 4
    native_rawcube = {
        (int(row["DateIndex"]), int(row["Sample"])): float(row["Value"])
        for row in raw_rows
    }
    native_scenarios = _read_native_scenarios(native_output / "scenariodata.csv.gz")
    native_deflated = np.empty_like(marks)
    native_raw = np.empty_like(marks)
    native_numeraire = np.ones_like(marks)
    native_deflated[0, :] = native_rawcube[(0, 0)]
    native_raw[0, :] = native_deflated[0, :]
    for date_index, day in enumerate(dates[1:], start=1):
        for path in range(4):
            assert raw_rows[(date_index - 1) * 4 + 1 + path]["Date"] == day.isoformat()
            native_deflated[date_index, path] = native_rawcube[(date_index, path + 1)]
            native_numeraire[date_index, path] = native_scenarios[(date_index, path, 4)]
            native_raw[date_index, path] = (
                native_deflated[date_index, path] * native_numeraire[date_index, path])

    # ORE rawcube values are serialized to four decimal places. Numeraires have
    # their independent scenario-data receipt and are compared at full precision.
    np.testing.assert_allclose(numeraires[1:], native_numeraire[1:], rtol=0., atol=5.e-11)
    np.testing.assert_allclose(marks, native_raw, rtol=0., atol=5.1e-5)
    np.testing.assert_allclose(deflated, native_deflated, rtol=0., atol=5.1e-5)
    assert _source_hash(roots["native"]) == _source_hash(roots["candidate"])
    assert not (roots["candidate"] / "Exposure" / "Output").exists()
