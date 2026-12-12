"""Fresh native ORE raw-cube parity for a bounded compounded ON cap."""
from __future__ import annotations

import csv
import json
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


def _configure_raw_tree(examples: Path, *, variant: str = "base") -> None:
    """Create the same direct EUR-EONIA cap inputs independently in both trees."""
    inputs = examples / "Input"
    exposure = examples / "Exposure" / "Input"
    expiries = ("6M", "1Y", "2Y", "3Y", "5Y")
    strikes = ("0.005", "0.015", "0.02", "0.025", "0.03", "0.04", "0.05")
    currency, index, calendar = ("GBP", "GBP-SONIA", "UK") if variant == "sonia" else (
        "EUR", "EUR-EONIA", "TARGET")
    option = "Floor" if variant == "sonia" else "Cap"
    option_strike = "0.005" if variant in {"sloped", "started", "sonia", "named_roles"} else "0.025"

    portfolio_path = exposure / "portfolio_capfloor.xml"
    tree = ET.parse(portfolio_path)
    portfolio = tree.getroot()
    trade = portfolio.find("Trade[@id='cap_01']")
    assert trade is not None
    for item in list(portfolio):
        if item is not trade:
            portfolio.remove(item)
    trade.set("id", f"ON-{currency}-{option}")
    leg = trade.find("./CapFloorData/LegData")
    assert leg is not None
    leg.find("./Currency").text = currency
    leg.find("./DayCounter").text = "ACT/360"
    rules = leg.find("./ScheduleData/Rules")
    assert rules is not None
    rules.find("./StartDate").text = "20160126" if variant == "started" else "20160208"
    rules.find("./EndDate").text = "20180126" if variant == "started" else "20180208"
    rules.find("./Tenor").text = "6M"
    rules.find("./Calendar").text = calendar
    floating = leg.find("./FloatingLegData")
    assert floating is not None
    floating.find("./Index").text = index
    floating.find("./IsInArrears").text = "true"
    floating.find("./FixingDays").text = "0"
    data = trade.find("CapFloorData")
    if variant == "named_roles":
        data.find("LongShort").text = "Long"
        ore_config = exposure / "ore_capfloor.xml"
        configured = ET.parse(ore_config)
        # Native libor pricing config discounts EUR on EUR6M but still
        # projects EUR-EONIA using EUR1D. Use it for both contexts.
        for role in ("pricing", "simulation"):
            configured.getroot().find(f"./Markets/Parameter[@name='{role}']").text = "libor"
        configured.write(ore_config, encoding="utf-8", xml_declaration=True)
    data.find("Caps").remove(data.find("./Caps/Cap"))
    ET.SubElement(data.find(f"{option}s"), option).text = option_strike
    tree.write(portfolio_path, encoding="utf-8", xml_declaration=True)

    curve_config = inputs / "curveconfig.xml"
    tree = ET.parse(curve_config)
    surface = next(node for node in tree.getroot().findall(
        "./CapFloorVolatilities/CapFloorVolatility")
        if node.findtext("./CurveId") == f"{currency}_CF_N")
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
        "IborIndex": index,
        "DayCounter": "Actual/365 (Fixed)",
        "Calendar": calendar,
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
    if variant == "sonia":
        ET.SubElement(tree.getroot().find("./Market/Indices"), "Index").text = index
    elif variant == "dense":
        tenors = tree.getroot().find("./Market/YieldCurves//Tenors")
        tenors.text = ",".join(("1W", "2W", *(f"{month}M" for month in range(1, 26)),
                                "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y"))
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
    if variant == "named_roles":
        product = ET.SubElement(engines, "Product", type="CapFloor_as_Swap")
        ET.SubElement(product, "Model").text = "DiscountedCashflows"
        ET.SubElement(product, "ModelParameters")
        ET.SubElement(product, "Engine").text = "DiscountingSwapEngine"
        ET.SubElement(product, "EngineParameters")
    tree.write(engine_path, encoding="utf-8", xml_declaration=True)

    market_data = inputs / "market_20160205.txt"
    vols = dict(zip(expiries, ("0.005", "0.007", "0.009", "0.011", "0.013"), strict=True))
    quotes = [
        f"20160205 CAPFLOOR/RATE_NVOL/{currency}/{expiry}/1D/0/0/{strike} "
        f"{vols[expiry] if variant == 'sloped' else '0.007'}"
        for expiry in expiries for strike in strikes
    ]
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


def _stage_and_run_native(tmp_path: Path, *, variant: str = "base"):
    source = ORE_GIT_ROOT / "Examples"
    if not ORE.is_file() or not (source / "Exposure" / "Input").is_dir():
        pytest.skip("pinned ORE source inputs or executable are unavailable")
    roots = {}
    for role in ("native", "candidate"):
        examples = tmp_path / role / "Examples"
        examples.mkdir(parents=True)
        shutil.copytree(source / "Input", examples / "Input")
        shutil.copytree(source / "Exposure" / "Input", examples / "Exposure" / "Input")
        _configure_raw_tree(examples, variant=variant)
        roots[role] = examples
    assert _source_hash(roots["native"]) == _source_hash(roots["candidate"])
    native_case = roots["native"] / "Exposure"
    candidate_case = roots["candidate"] / "Exposure"
    subprocess.run([str(ORE), "Input/ore_capfloor.xml"], cwd=native_case,
                   capture_output=True, text=True, check=True, timeout=180)
    assert _source_hash(roots["native"]) == _source_hash(roots["candidate"])
    assert not (candidate_case / "Output").exists()
    return native_case, candidate_case


def test_native_overnight_capfloor_raw_and_deflated_cube_parity(tmp_path):
    native_case, candidate_case = _stage_and_run_native(tmp_path)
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

    entrypoint = candidate_case / "Input" / "ore_capfloor.xml"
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
    assert _source_hash(native_case.parent) == _source_hash(candidate_case.parent)
    assert not (candidate_case / "Output").exists()



def _report_rows(directory: Path, filename: str) -> list[dict[str, str]]:
    with (directory / filename).open() as stream:
        return list(csv.DictReader(stream))


def _run_and_compare_cli(native_case: Path, candidate_case: Path):
    from ingot.cli import main

    assert main([str(candidate_case / "Input/ore_capfloor.xml")]) == 0
    native = native_case / "Output/capfloor"
    candidate = candidate_case / "Output/capfloor"
    assert (native / "npv.csv").read_bytes() == (candidate / "npv.csv").read_bytes()
    fields = {"Amount", "Coupon", "Accrual", "AccruedAmount", "fixingValue", "Notional",
              "DiscountFactor", "PresentValue", "FXRate(Local-Base)", "PresentValue(Base)",
              "FloorStrike", "CapStrike", "FloorVolatility", "CapVolatility",
              "EffectiveFloorVolatility", "EffectiveCapVolatility"}
    native_flows = _report_rows(native, "flows.csv")
    candidate_flows = _report_rows(candidate, "flows.csv")
    assert len(native_flows) == len(candidate_flows) == 4
    for left, right in zip(native_flows, candidate_flows, strict=True):
        assert left.keys() == right.keys()
        for name, value in left.items():
            if name not in fields or value == "#N/A":
                assert right[name] == value, name
            else:
                assert float(right[name]) == pytest.approx(float(value), rel=0., abs=2.e-10), name
    manifest = json.loads((candidate / "ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"]
    assert not manifest["complete"]  # additional results are not silently fabricated
    assert (native / "xva.csv").read_bytes() == (candidate / "xva.csv").read_bytes()
    assert _source_hash(native_case.parent) == _source_hash(candidate_case.parent)
    return native, candidate


def _cube_pairs(native, candidate):
    left, right = _report_rows(native, "rawcube.csv"), _report_rows(candidate, "rawcube.csv")
    assert len(left) == len(right) == 325
    for a, b in zip(left, right, strict=True):
        assert {k: v for k, v in a.items() if k != "Value"} == {
            k: v for k, v in b.items() if k != "Value"}
        yield a, float(a["Value"]), float(b["Value"])


def test_native_overnight_report_and_cube_use_different_t0_curve_grids(tmp_path):
    # Change only the simulation yield-curve tenors; today's-market report
    # must stay invariant while cube t0 follows the denser simulation grid.
    pair_by_grid = {grid: _stage_and_run_native(tmp_path / grid, variant=grid)
                    for grid in ("base", "dense")}
    by_grid = {grid: _run_and_compare_cli(*pair) for grid, pair in pair_by_grid.items()}
    (base, base_cli), (dense, dense_cli) = (by_grid[grid] for grid in ("base", "dense"))
    assert (base / "npv.csv").read_bytes() == (dense / "npv.csv").read_bytes()
    report = float(_report_rows(base, "npv.csv")[0]["NPV"])
    initial = []
    for native, candidate in ((base, base_cli), (dense, dense_cli)):
        pairs = list(_cube_pairs(native, candidate))
        assert all(left == right for _, left, right in pairs)
        initial.append(pairs[0][1])
    assert initial[0] != initial[1] != report
    assert abs(initial[1] - report) < abs(initial[0] - report)


@pytest.mark.parametrize("variant", ("started", "sonia", "sloped"))
def test_native_overnight_optionlet_public_xml_scoped_parity(tmp_path, variant):
    native, candidate = _run_and_compare_cli(*_stage_and_run_native(tmp_path, variant=variant))
    pairs = list(_cube_pairs(native, candidate))
    # Full published paths: exercise fixing-date forecasts and their
    # subsequent release, not just t0 or rows before anything has fixed.
    for row, left, right in pairs:
        assert left == right, (variant, row["Date"], row["Sample"])
    if variant == "started":
        first = _report_rows(candidate, "flows.csv")[0]
        assert first["AccrualStartDate"] < "2016-02-05" < first["fixingDate"]
        assert float(first["PresentValue"]) != 0.
    elif variant == "sonia":
        assert _report_rows(candidate, "flows.csv")[0]["EffectiveFloorVolatility"] != "#N/A"

def test_native_overnight_long_cap_with_named_discount_and_projection_roles(tmp_path):
    native, candidate = _run_and_compare_cli(
        *_stage_and_run_native(tmp_path, variant="named_roles"))
    pairs = list(_cube_pairs(native, candidate))
    assert all(left == right for _, left, right in pairs)
    cube_initial = pairs[0][2]
    assert cube_initial > 0
    ordinary = float(_report_rows(candidate, "npv.csv")[0]["NPV"])
    assert ordinary > 0 and ordinary != cube_initial
    assert any(float(row["CVA"]) > 0 for row in _report_rows(candidate, "xva.csv"))
