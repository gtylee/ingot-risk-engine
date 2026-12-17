"""Expanded original combined scoped native MarketRisk run, independently verified."""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.ore_market_risk_combined import reprice_combined_market_risk_scope
from ingot.adapters.report_inputs.market_risk_combined import build_combined_market_risk_reports


_SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", str(ORE_GIT_ROOT)))
_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
_TRADES = ("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y",
           "FX_CALL_OPTION", "FX_PUT_OPTION", "EquityOption1", "EquityOption2", "CDS", "INDEX_CDS",
           "CC_SWAP_EUR_USD", "CC_SWAP_EUR_USD_RESET", "SWAP_1M_OIS_EUR", "SWAP_1M_OIS_EUR_OISLEGBPS",
           "CAP_EUR", "FLOOR_EUR", "CAP_USD", "FLOOR_USD", "SWAPTION", "CPI_Swap", "YearOnYear_Swap")
_REPORT_TOLERANCE = 0.005001  # native default precision is two decimals
_PUBLICATION_THRESHOLD = 1e-6


def _archive_raw(destination: Path) -> None:
    exists = subprocess.run(
        ["git", "-C", str(_SOURCE), "cat-file", "-e", f"{_COMMIT}^{{commit}}"],
        check=False, capture_output=True,
    )
    if exists.returncode != 0:
        pytest.skip(f"pinned ORE source {_COMMIT} is unavailable")
    raw = subprocess.run(
        ["git", "-C", str(_SOURCE), "archive", _COMMIT,
         "Examples/Input", "Examples/MarketRisk/Input"],
        check=True, capture_output=True,
    )
    destination.mkdir()
    with tarfile.open(fileobj=BytesIO(raw.stdout), mode="r:") as archive:
        archive.extractall(destination, filter="data")


def _scope_native(case: Path) -> None:
    portfolio = case / "Input/portfolio_parsensi.xml"
    tree = ET.parse(portfolio)
    root = tree.getroot()
    assert set(_TRADES) == {row.get("id") for row in root if row.get("id") in _TRADES}
    for row in list(root):
        if row.get("id") not in _TRADES:
            root.remove(row)
    tree.write(portfolio, encoding="utf-8")
    entrypoint = case / "Input/ore_sensi.xml"
    tree = ET.parse(entrypoint)
    # Keep original sensitivity model, par control, market selector,
    # instruments and shifts. Avoid unrelated curves reporting.
    tree.find("./Analytics/Analytic[@type='curves']/Parameter[@name='active']").text = "N"
    tree.write(entrypoint, encoding="utf-8")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))




@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="selective fresh native combined risk comparison is opt-in")
def test_combined_original_rates_fx_equity_credit_against_same_input_native(tmp_path):
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE",
        str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"),
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    ingot_tree = tmp_path / "ingot"
    _archive_raw(ingot_tree)
    native_tree = tmp_path / "native"
    shutil.copytree(ingot_tree, native_tree)
    native_case, ingot_case = (native_tree / "Examples/MarketRisk",
                                ingot_tree / "Examples/MarketRisk")
    _scope_native(native_case)
    assert not (ingot_case / "Output").exists()
    assert not (ingot_case / "ExpectedOutput").exists()
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case, check=True,
                   capture_output=True, text=True, timeout=120)
    output = native_case / "Output/Sensi"

    valuation = reprice_combined_market_risk_scope(ingot_case / "Input/ore_sensi.xml")
    reports = build_combined_market_risk_reports(valuation)
    assert set(t.trade_id for t in valuation.trades) == set(_TRADES)
    assert len(valuation.source_trades) == 24 and len(valuation.excluded_trades) == 3
    assert len(valuation.axes) == 321 and len(valuation.par_matrix.raw_keys) == 277
    assert [len(block.keys) for block in valuation.par_matrix.blocks] == [233, 32, 12]
    assert len(valuation.source_sha256) == 10
    assert "simulation market omits index USD-SIFMA" in dict(valuation.excluded_trades)["SWAP_SIFMA"]
    for trade in valuation.trades:
        if trade.scope == "cds":
            assert len(trade.source_invariant_keys) == 64
            assert all(key.kind == "INDEX_CURVE" for key in trade.source_invariant_keys)
            # The ordinary source XML filters cross-gamma to the configured
            # discount/index curve families. Credit hazard factors remain
            # independently reportable, but must not leak into unrequested
            # credit-credit or rate-credit cross terms.
            assert all(
                first.kind != "SURVIVAL_PROBABILITY"
                and second.kind != "SURVIVAL_PROBABILITY"
                for first, second in (cross.factors for cross in trade.repricing.crosses)
            )
    assert not reports.complete

    # All sensitivity and par monetary rows, shifts, labels, schema and
    # ordering are exact at native report precision. The only changes to the native raw copy were
    # selected portfolio IDs and disabling unrelated curves reporting.
    for filename, count in (
        ("sensitivity.csv", 879), ("parsensitivity.csv", 667),
    ):
        candidate = list(csv.DictReader(StringIO(reports.files[filename])))
        native = _rows(output / filename)
        assert len(candidate) == len(native) == count
        assert candidate == native

    # Two reset CCS joint scenarios are within one reporting cent on
    # multi-million NPVs; all scenario IDs and other fields remain exact.
    scenarios = list(csv.DictReader(StringIO(reports.files["scenario.csv"])))
    native_scenarios = _rows(output / "scenario.csv")
    assert len(scenarios) == len(native_scenarios) == 15473
    differences = [(a, b) for a, b in zip(scenarios, native_scenarios, strict=True) if a != b]
    assert len(differences) <= 2
    for actual, expected in differences:
        assert {k for k in actual if actual[k] != expected[k]} == {"Scenario NPV"}
        assert actual["#TradeId"] == "CC_SWAP_EUR_USD_RESET"
        assert abs(float(actual["Scenario NPV"]) - float(expected["Scenario NPV"])) <= .010001

    native = {r["#Key"]: r for r in _rows(output / "sensitivity_config.csv")}
    selected = list(csv.DictReader(StringIO(reports.files["sensitivity_config.csv"])))
    assert len(native) == 436 and len(selected) == 436
    assert all(r == native[r["#Key"]] for r in selected)
    selected_rate_fx = {r["#Key"] for r in selected
                        if r["#Key"].split("/", 1)[0] in {"DiscountCurve", "IndexCurve", "FXSpot"}}
    native_rate_fx = {key for key in native
                      if key.split("/", 1)[0] in {"DiscountCurve", "IndexCurve", "FXSpot"}}
    assert selected_rate_fx == native_rate_fx and len(selected_rate_fx) == 210
    selected_zc = {r["#Key"] for r in selected if r["#Key"].startswith("ZeroInflationCurve/")}
    native_zc = {key for key in native if key.startswith("ZeroInflationCurve/")}
    assert selected_zc == native_zc and len(selected_zc) == 22
    selected_spots = {r["#Key"] for r in selected if r["#Key"].startswith("EquitySpot/")}
    native_spots = {key for key in native if key.startswith("EquitySpot/")}
    assert selected_spots == native_spots and len(selected_spots) == 4
    selected_survival = {r["#Key"] for r in selected if r["#Key"].startswith("SurvivalProbability/")}
    native_survival = {key for key in native if key.startswith("SurvivalProbability/")}
    assert selected_survival == native_survival and len(selected_survival) == 55
    selected_optionlets = {r["#Key"] for r in selected if r["#Key"].startswith("OptionletVolatility/")}
    native_optionlets = {key for key in native if key.startswith("OptionletVolatility/")}
    assert selected_optionlets == native_optionlets and len(selected_optionlets) == 78
    assert all(native[key]["Factor"] == "na" for key in native_optionlets
               if key.rsplit("/", 1)[-1] in {"30", "31", "32", "33", "36", "37", "38", "39", "40"})
    selected_fx_vol = {r["#Key"] for r in selected if r["#Key"].startswith("FXVolatility/")}
    native_fx_vol = {key for key in native if key.startswith("FXVolatility/")}
    assert selected_fx_vol == native_fx_vol and len(selected_fx_vol) == 8
    selected_security = {r["#Key"] for r in selected if r["#Key"].startswith("SecuritySpread/")}
    native_security = {key for key in native if key.startswith("SecuritySpread/")}
    assert selected_security == native_security == {
        "SecuritySpread/SECURITY_1/0", "SecuritySpread/SECURITY_2/0", "SecuritySpread/SECURITY_3/0"}
    assert all(native[key]["BaseValue"] == "0.00000000" and native[key]["ShiftSize"] == "0.00010000"
               for key in native_security)
    selected_cds_vol = {r["#Key"] for r in selected if r["#Key"].startswith("CDSVolatility/")}
    native_cds_vol = {key for key in native if key.startswith("CDSVolatility/")}
    assert selected_cds_vol == native_cds_vol == {
        "CDSVolatility/CDXIG/0", "CDSVolatility/CDXIG/1", "CDSVolatility/CDXIG/2"}
    assert all(selected_row == native[selected_row["#Key"]]
               for selected_row in selected if selected_row["#Key"].startswith("CDSVolatility/"))
    selected_base_corr = {r["#Key"] for r in selected if r["#Key"].startswith("BaseCorrelation/")}
    native_base_corr = {key for key in native if key.startswith("BaseCorrelation/")}
    assert selected_base_corr == native_base_corr == {
        f"BaseCorrelation/CDXIG/{index}" for index in range(5)}
    assert all(selected_row == native[selected_row["#Key"]]
               for selected_row in selected if selected_row["#Key"].startswith("BaseCorrelation/"))
    # Source native FX option display sentinel must never change actual
    # simulation volatility node values or finite-difference shifts.
    sentinel = [axis for axis in valuation.axes.values() if axis.reported_shift == 0.]
    assert len(sentinel) > 4
    assert all(axis.actual_shift > 0 and axis.base_value > 0 and axis.reported_base == 0
               for axis in sentinel)

    # Normal cap par implied-vol solver has native 1e-6 x-accuracy;
    # preserve exact economic rows and bound its numerical matrix residuals.
    actual_par = list(csv.DictReader(StringIO(reports.files["scenario_par_rates.csv"])))
    native_par = _rows(output / "scenario_par_rates.csv")
    assert len(actual_par) == len(native_par) == 277
    for actual, expected in zip(actual_par, native_par, strict=True):
        assert actual["#ParKey"] == expected["#ParKey"]
        for col in ("BaseParRate", "ScenarioParRate"):
            assert abs(float(actual[col])-float(expected[col])) <= 4e-12
    for filename, keys, column, tolerance in (
        ("jacobi.csv", ("#ParFactor", "RawFactor"), "ParSensitivity", 1e-7),
        ("jacobi_inverse.csv", ("#RawFactor(z)", "ParFactor(c)"), "dz/dc", 5.1e-7),
    ):
        native = {tuple(r[k] for k in keys): float(r[column]) for r in _rows(output / filename)}
        candidate = {tuple(r[k] for k in keys): float(r[column])
                     for r in csv.DictReader(StringIO(reports.files[filename]))}
        assert max((abs(native[k]) for k in native.keys()-candidate.keys()),default=0.) < 4e-12
        assert max((abs(candidate[k]) for k in candidate.keys()-native.keys()),default=0.) < 4e-11
        assert max(abs(candidate.get(k, 0) - native.get(k, 0))
                   for k in candidate.keys() | native.keys()) < tolerance

    receipt = json.loads(reports.files["sensitivity_scope.json"])
    assert receipt["complete"] is False and set(receipt["trade_ids"]) == set(_TRADES)
    assert receipt["source_sha256"] == dict(valuation.source_sha256)
    assert set(receipt["files"]) == set(reports.files)
    assert any(row.status == "unsupported" and row.category == "trade" for row in reports.coverage)
    assert any(row.status == "source_invariant" and row.category == "trade_factor" for row in reports.coverage)
    assert any(row.status == "deferred" and row.identifier == "cashflow/flows.csv" for row in reports.coverage)
    assert not (ingot_case / "Output").exists()


def test_inflation_inventory_omits_unselected_simulation_curve(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_inflation_inventory import (
        build_configured_inflation_inventory,
    )
    root = tmp_path / "ingot-inflation-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    market = case / "Input/todaysmarket.xml"
    tree = ET.parse(market)
    section = tree.getroot().find("./ZeroInflationIndexCurves[@id='default']")
    for node in list(section):
        if node.tag == "ZeroInflationIndexCurve" and node.get("name") == "EUHICPXT":
            section.remove(node)
    tree.write(market, encoding="utf-8")
    inventory = build_configured_inflation_inventory(case / "Input/ore_sensi.xml")
    assert "ZeroInflationCurve/EUHICPXT" in inventory.omitted_factors
    assert not any(entry.shift.key.kind == "ZERO_INFLATION_CURVE"
                   and entry.shift.key.qualifier == "EUHICPXT" for entry in inventory.entries)


def test_equity_spot_inventory_omits_unselected_market_curve(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_equity_spot_inventory import (
        build_configured_equity_spot_inventory,
    )
    root = tmp_path / "ingot-equity-spot-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    market = case / "Input/todaysmarket.xml"
    tree = ET.parse(market)
    section = tree.getroot().find("./EquityCurves[@id='default']")
    for node in list(section):
        if node.tag == "EquityCurve" and node.get("name") == "FTSE":
            section.remove(node)
    tree.write(market, encoding="utf-8")
    inventory = build_configured_equity_spot_inventory(case / "Input/ore_sensi.xml")
    assert "EquitySpot/FTSE" in inventory.omitted_factors
    assert not any(entry.shift.key.kind == "EQUITY_SPOT"
                   and entry.shift.key.qualifier == "FTSE" for entry in inventory.entries)


def test_credit_inventory_omits_missing_selected_default_curve(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_credit_inventory import build_configured_credit_inventory
    root = tmp_path / "ingot-credit-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    market = case / "Input/todaysmarket.xml"
    tree = ET.parse(market)
    section = tree.getroot().find("./DefaultCurves[@id='default']")
    for node in list(section):
        if node.tag == "DefaultCurve" and node.get("name") == "CPTY_C":
            section.remove(node)
    tree.write(market, encoding="utf-8")
    inventory = build_configured_credit_inventory(case / "Input/ore_sensi.xml")
    assert "SurvivalProbability/CPTY_C" in inventory.omitted_factors
    assert not any(entry.shift.key.kind == "SURVIVAL_PROBABILITY"
                   and entry.shift.key.qualifier == "CPTY_C" for entry in inventory.entries)


def test_optionlet_inventory_omits_unselected_simulation_strike(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_optionlet_inventory import (
        build_configured_optionlet_inventory,
    )
    root = tmp_path / "ingot-optionlet-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    strikes_node = tree.getroot().find("./Market/CapFloorVolatilities/Strikes")
    strikes = (strikes_node.text or "").split(",")
    assert "0.02" in strikes
    strikes_node.text = ",".join(value for value in strikes if value != "0.02")
    tree.write(simulation, encoding="utf-8")
    inventory = build_configured_optionlet_inventory(case / "Input/ore_sensi.xml")
    assert inventory
    assert all(entry.shift.key.coordinate_value("strike") != "0.02" for entry in inventory)


def test_fx_vol_inventory_omits_missing_selected_source(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_fx_vol_inventory import build_configured_fx_vol_inventory
    root = tmp_path / "ingot-fx-vol-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    market = case / "Input/todaysmarket.xml"
    tree = ET.parse(market)
    section = tree.getroot().find("./FxVolatilities[@id='default']")
    for node in list(section):
        if node.tag == "FxVolatility" and node.get("pair") == "EURGBP":
            section.remove(node)
    tree.write(market, encoding="utf-8")
    inventory = build_configured_fx_vol_inventory(
        case / "Input/ore_sensi.xml",
        trade_ids=("SWAP_EUR", "SWAP_USD", "FXFWD_EURUSD_10Y"))
    assert "FXVolatility/GBPEUR" in inventory.omitted_factors
    assert not any(entry.shift.key.qualifier == "GBPEUR" for entry in inventory.entries)


def test_security_spread_inventory_uses_selected_alias_and_omits_missing_mapping(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_security_spread_inventory import (
        build_configured_security_spread_inventory,
    )
    root = tmp_path / "ingot-security-spread"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    market = case / "Input/todaysmarket.xml"
    tree = ET.parse(market)
    tm = tree.getroot()
    ET.SubElement(tm, "Configuration", id="xois_eur").append(ET.Element("SecuritiesId"))
    tm.find("./Configuration[@id='xois_eur']/SecuritiesId").text = "selected"
    section = ET.SubElement(tm, "Securities", id="selected")
    ET.SubElement(section, "Security", name="SECURITY_3").text = "Security/SECURITY_1"
    tree.write(market, encoding="utf-8")
    inventory = build_configured_security_spread_inventory(
        case / "Input/ore_sensi.xml",
        trade_ids=("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y"))
    by_name = {entry.shift.key.qualifier: entry for entry in inventory.entries}
    assert by_name["SECURITY_3"].shift.source_key.value == "BOND/YIELD_SPREAD/SECURITY_1"
    assert by_name["SECURITY_2"].shift.source_key.value == "BOND/YIELD_SPREAD/SECURITY_2"

    ET.SubElement(section, "Security", name="SECURITY_2").text = "Security/MISSING"
    tree.write(market, encoding="utf-8")
    incomplete = build_configured_security_spread_inventory(
        case / "Input/ore_sensi.xml",
        trade_ids=("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y"))
    assert "SecuritySpread/SECURITY_2" in incomplete.omitted_factors
    assert "SecuritySpread/SECURITY_3" not in incomplete.omitted_factors
    assert "SECURITY_2" not in {entry.shift.key.qualifier for entry in incomplete.entries}


def test_credit_volatility_inventories_omit_missing_selected_source_quotes(tmp_path):
    from ingot.adapters.risk_inputs.market_risk_credit_vol_inventory import (
        build_configured_base_correlation_inventory, build_configured_cds_vol_inventory,
    )
    root = tmp_path / "ingot-credit-vol-inventory"
    _archive_raw(root)
    case = root / "Examples/MarketRisk"
    ore = case / "Input/ore_sensi.xml"
    ids = ("SWAP_EUR", "SWAP_EUR_12Y", "SWAP_USD", "FXFWD_EURUSD_10Y")
    market_data = root / "Examples/Input/market_20160205.txt"
    lines = market_data.read_text().splitlines()
    market_data.write_text("\n".join(line for line in lines
                                    if "INDEX_CDS_OPTION/RATE_LNVOL/CDXIG/6M" not in line) + "\n")
    cds = build_configured_cds_vol_inventory(ore, trade_ids=ids)
    assert not any(entry.shift.key.qualifier == "CDXIG" for entry in cds.entries)
    assert "CDSVolatility/CDXIG" in cds.omitted_factors

    _archive_raw(root / "base-correlation")
    base_case = root / "base-correlation/Examples/MarketRisk"
    base_data = root / "base-correlation/Examples/Input/market_20160205.txt"
    lines = base_data.read_text().splitlines()
    base_data.write_text("\n".join(line for line in lines
                                    if "CDS_INDEX/BASE_CORRELATION/CDXIG/1D/0.10" not in line) + "\n")
    base = build_configured_base_correlation_inventory(base_case / "Input/ore_sensi.xml", trade_ids=ids)
    assert len(base.entries) == 4
    assert "BaseCorrelation/CDXIG" in base.omitted_factors
    assert all(entry.shift.key.coordinate_value("pillar") != "0.1/1D" for entry in base.entries)


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh unchanged original native risk source audit is opt-in")
def test_original_source_sifma_has_pricing_but_no_native_sensitivity(tmp_path):
    """Absence from native sensitivity is a source failure, not a zero-risk result."""
    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE",
        str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE"),
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    _archive_raw(tmp_path / "native")
    case = tmp_path / "native/Examples/MarketRisk"
    # No modification of any input, including original 24-trade portfolio
    # and all enabled analytics. The archive is the independent raw source.
    inputs = {name: (case/"Input"/name).read_bytes() for name in (
        "ore_sensi.xml", "portfolio_parsensi.xml", "simulation.xml",
        "sensitivity.xml", "todaysmarket.xml")}
    assert len(ET.fromstring(inputs["portfolio_parsensi.xml"])) == 24
    assert ET.fromstring(inputs["todaysmarket.xml"]).find(".//Index[@name='USD-SIFMA']").text == "Yield/USD/USDBMA"
    assert "USD-SIFMA" not in {
        n.text for n in ET.fromstring(inputs["simulation.xml"]).findall("./Market/Indices/Index")}
    assert ET.fromstring(inputs["sensitivity.xml"]).find("./IndexCurves/IndexCurve[@index='USD-SIFMA']") is None
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=case,
                   check=True, capture_output=True, text=True, timeout=120)
    assert inputs == {name: (case/"Input"/name).read_bytes() for name in inputs}
    output = case / "Output/Sensi"
    npvs = {row["#TradeId"]: row for row in _rows(output/"npv.csv")}
    assert float(npvs["SWAP_SIFMA"]["NPV"]) == pytest.approx(-14207.676550, abs=1e-6)
    assert float(npvs["SWAP_SIFMA"]["NPV(Base)"]) == pytest.approx(-12547.215670, abs=1e-6)
    for report in ("sensitivity.csv", "parsensitivity.csv", "scenario.csv"):
        assert all(row["#TradeId"] != "SWAP_SIFMA" for row in _rows(output/report))
    assert all("USD-SIFMA" not in row["#Key"] for row in _rows(output/"sensitivity_config.csv"))
    errors = [json.loads(line) for line in (output/"log_structured.json").read_text().splitlines() if line.strip()]
    assert any(row["category"] == "Error" and row["group"] == "Trade"
               and "USD-SIFMA" in row["message"] and "ibor index" in row["message"]
               and {"name": "tradeId", "value": "SWAP_SIFMA"} in row["sub_fields"]
               and {"name": "exceptionType", "value": "Error building trade for context 'sensi analysis'"} in row["sub_fields"]
               for row in errors)


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                    reason="fresh native mixed ordinary comparison is opt-in")
def test_original_source_mixed_ordinary_reports_match_native(tmp_path):
    from decimal import Decimal

    from ingot.cli import main

    executable = Path(os.environ.get(
        "INGOT_ORE_EXECUTABLE", str(_SOURCE / "build/apple-make-relwithdebinfo-arm64/App/ORE")
    )).resolve()
    if not executable.is_file():
        pytest.skip("native ORE executable unavailable")
    _archive_raw(tmp_path / "native")
    _archive_raw(tmp_path / "candidate")
    native_case = tmp_path / "native/Examples/MarketRisk"
    candidate_case = tmp_path / "candidate/Examples/MarketRisk"
    subprocess.run([str(executable), "Input/ore_sensi.xml"], cwd=native_case,
                   check=True, capture_output=True, text=True, timeout=120)
    # Ordinary reports complete independently of deferred risk analytics.
    assert main([str(candidate_case / "Input/ore_sensi.xml")]) == 255
    expected, actual = (p / "Output/Sensi" for p in (native_case, candidate_case))
    manifest = json.loads((actual / "ingot_original_report_manifest.json").read_text())
    for analytic, filename, key_columns, count in (
        ("npv", "npv.csv", ("#TradeId",), 24),
        ("cashflow", "flows.csv", ("#TradeId", "CashflowNo", "LegNo", "Type"), 894),
    ):
        oracle, result = _rows(expected / filename), _rows(actual / filename)
        assert len(oracle) == len(result) == count
        assert tuple(oracle[0]) == tuple(result[0])
        def index(rows):
            return {tuple(row[c] for c in key_columns): row for row in rows}
        native_rows, candidate_rows = index(oracle), index(result)
        assert len(native_rows) == len(candidate_rows) == count
        assert native_rows.keys() == candidate_rows.keys()
        for key, row in native_rows.items():
            for column, native_value in row.items():
                candidate_value = candidate_rows[key][column]
                if candidate_value == native_value:
                    continue
                # Converted notionals retain the existing two-decimal report tolerance.
                tolerance = (_REPORT_TOLERANCE if column == "Notional(Base)"
                             else _PUBLICATION_THRESHOLD)
                assert abs(Decimal(candidate_value) - Decimal(native_value)) <= Decimal(
                    str(tolerance)), (key, column)
        assert any(r["name"] == f"analytic:{analytic}" and r["status"] == "COMPLETE"
                   and r["row_count"] == count for r in manifest["artifacts"])
