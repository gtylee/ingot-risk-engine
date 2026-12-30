"""Public CLI coverage for the rates-only MarketRisk publication boundary."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import os
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from ingot.cli import main


def test_jacobian_plan_marks_output_jacobi_inert_without_par_sensitivity():
    from xml.etree import ElementTree as ET

    from ingot.adapters.report_inputs.market_risk_rates_only_cli import (
        _jacobian_reports_requested,
    )
    from ingot.adapters.report_inputs.ore_request import read_ore_report_request

    no_par = read_ore_report_request(ET.fromstring("""
      <ORE><Analytics><Analytic type="sensitivity">
        <Parameter name="active">Y</Parameter>
        <Parameter name="parSensitivity">N</Parameter>
        <Parameter name="outputJacobi">YES</Parameter>
      </Analytic></Analytics></ORE>
    """))
    risk = no_par.active_by_name["sensitivity"]
    assert not _jacobian_reports_requested(no_par, risk)
    assert no_par.option_contract("sensitivity", "outputJacobi").status.value == "native_inert"

    par = read_ore_report_request(ET.fromstring("""
      <ORE><Analytics><Analytic type="sensitivity">
        <Parameter name="active">Y</Parameter>
        <Parameter name="parSensitivity">Y</Parameter>
        <Parameter name="outputJacobi">Y</Parameter>
      </Analytic></Analytics></ORE>
    """))
    assert _jacobian_reports_requested(par, par.active_by_name["sensitivity"])

    inactive = read_ore_report_request(ET.fromstring("""
      <ORE><Analytics><Analytic type="sensitivity">
        <Parameter name="active">N</Parameter>
        <Parameter name="parSensitivity">N</Parameter>
        <Parameter name="outputJacobi">Y</Parameter>
      </Analytic></Analytics></ORE>
    """))
    assert "sensitivity" not in inactive.active_by_name


def _single_trade_case(tmp_path, trade_id):
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    examples = tmp_path / "Examples"
    shutil.copytree(fixtures / "ore_mpor_predecessor/Examples/Input", examples / "Input")
    inputs = examples / "MarketRisk/Input"
    shutil.copytree(fixtures / "ore_market_risk_credit", inputs)
    entry = inputs / "ore_sensi.xml"
    p = inputs / "portfolio_parsensi.xml"
    portfolio = ET.parse(p)
    for trade in list(portfolio.getroot()):
        if trade.get("id") != trade_id:
            portfolio.getroot().remove(trade)
    assert len(portfolio.getroot()) == 1
    portfolio.write(p)
    return entry


def _override_curve(entry, curve_id, *, omit_quote=None, interpolation=None,
                    family="YieldCurves", override_id=None):
    base = ET.parse(entry.parent.parent.parent / "Input/curveconfig.xml").getroot()
    curve = next(c for c in base.findall("./YieldCurves/YieldCurve")
                 if c.findtext("CurveId") == curve_id)
    curve = ET.fromstring(ET.tostring(curve))
    if override_id is not None:
        curve.find("./CurveId").text = override_id
    if omit_quote is not None:
        for quote in list(curve.findall(".//Quote")):
            if quote.text == omit_quote:
                parent = next(node for node in curve.iter()
                              if quote in list(node))
                parent.remove(quote)
                break
        else:
            raise AssertionError(f"quote not found: {omit_quote}")
    if interpolation is not None:
        curve.find("./InterpolationMethod").text = interpolation
    override = ET.Element("CurveConfiguration")
    section = ET.SubElement(override, family)
    section.append(curve)
    path = entry.parent / "curve-override.xml"
    path.write_bytes(ET.tostring(override, encoding="utf-8", xml_declaration=True))
    tree = ET.parse(entry)
    ET.SubElement(tree.getroot().find("Setup"), "Parameter",
                  name="curveConfigOverride").text = path.name
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    return path


def _clear_curve_override(entry):
    tree = ET.parse(entry)
    setup = tree.getroot().find("Setup")
    for node in list(setup.findall("Parameter")):
        if node.get("name") == "curveConfigOverride":
            setup.remove(node)
    tree.write(entry, encoding="utf-8", xml_declaration=True)

@pytest.fixture
def rates_only_case(tmp_path):
    return _single_trade_case(tmp_path, "SWAP_EUR")


@pytest.mark.parametrize(("trade_id", "kind", "axis", "tenors"), [
    ("SWAP_EUR", "DISCOUNT_CURVE", "pillar", ("2Y", "5Y")),
    ("SWAP_EUR", "INDEX_CURVE", "tenor", ("2Y", "5Y")),
    ("FXFWD_EURUSD_10Y", "DISCOUNT_CURVE", "pillar", ("5Y", "10Y")),
])
def test_market_risk_receipts_distinguish_swapped_pillars(
    tmp_path, monkeypatch, trade_id, kind, axis, tenors,
):
    from ingot.adapters.risk_inputs import ore_market_risk_pricing, ore_market_risk_rates
    from ingot.adapters.risk_inputs.market_risk_scope import (
        reprice_market_risk_node_scope, reprice_market_risk_rates_scope,
    )

    entry = _single_trade_case(tmp_path, trade_id)
    rates = trade_id == "SWAP_EUR"

    class CheckedValuation(Exception):
        pass

    def check(*, base_values, evaluate, **_):
        # Drive the real callback directly; the CLI tests cover the full shock sweep.
        qualifier = "EUR" if kind == "DISCOUNT_CURVE" else "EUR-EURIBOR-6M"
        first, second = (next(key for key in base_values
                              if key.kind == kind and key.qualifier == qualifier
                              and key.coordinate_value(axis) == tenor)
                         for tenor in tenors)
        low = (base_values[first] + base_values[second]) / 2
        left = {**base_values, first: low, second: low + 0.0001}
        right = {**left, first: left[second], second: left[first]}

        left_result, right_result = evaluate(left), evaluate(right)
        assert abs(left_result.npv - right_result.npv) > 0.01
        assert left_result.fingerprint != right_result.fingerprint
        assert left_result == evaluate(dict(reversed(left.items())))
        assert evaluate(base_values) == evaluate(dict(reversed(base_values.items())))
        raise CheckedValuation

    module = ore_market_risk_rates if rates else ore_market_risk_pricing
    monkeypatch.setattr(module, "reprice_factor_sensitivities", check)
    with pytest.raises(CheckedValuation):
        if rates:
            reprice_market_risk_rates_scope(entry, trade_ids=(trade_id,))
        else:
            reprice_market_risk_node_scope(entry)


def test_node_receipt_keeps_axis_type_fx_orientation_and_context():
    from ingot.adapters.risk_inputs.ore_market_risk_pricing import _node_state_fingerprint
    from ingot.risk_factors import RiskFactorKey

    def receipt(key, context=("market",)):
        return _node_state_fingerprint({key: 1.0}, context=context)

    base = RiskFactorKey("INDEX_CURVE", "CAD-CORRA", {"tenor": "2"})
    same = RiskFactorKey("INDEX_CURVE", "CAD-CORRA", {"TENOR": "2"})
    assert receipt(base) == receipt(same)
    assert receipt(base) != receipt(RiskFactorKey("INDEX_CURVE", "CAD-CORRA", {"tenor": 2}))
    assert receipt(base) != receipt(RiskFactorKey("INDEX_CURVE", "CAD-CORRA", {"pillar": "2"}))
    assert receipt(base) != receipt(base, context=("other_market",))
    assert receipt(RiskFactorKey("FX_SPOT", "CAD/USD")) != receipt(
        RiskFactorKey("FX_SPOT", "USD/CAD"))


def _configure_case(entry, risk_active, toggle, destination):
    root = ET.parse(entry)
    root.find("./Setup/Parameter[@name='outputPath']").text = f"Output/{destination}"
    root.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = risk_active
    curves = root.find("./Analytics/Analytic[@type='curves']")
    curves.find("Parameter[@name='active']").text = "N"
    if toggle is not None:
        ET.SubElement(curves, "Parameter", name="outputTodaysMarketCalibration").text = toggle
    path = entry.with_name(f"{destination}.xml")
    root.write(path)
    return path


def _set_index_curve(entry, index, reference):
    path = entry.parent / "todaysmarket.xml"
    tree = ET.parse(path)
    node = tree.find(f"./IndexForwardingCurves/Index[@name='{index}']")
    assert node is not None
    node.text = reference
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _bump_market_quote(entry, quote, bump=0.0001):
    source = ET.parse(entry).getroot()
    market_name = source.findtext("./Setup/Parameter[@name='marketDataFile']")
    market = (entry.parent / market_name).resolve()
    lines = market.read_text().splitlines()
    found = [i for i, line in enumerate(lines)
             if line.startswith(f"20160205 {quote} ")]
    assert len(found) == 1
    index = found[0]
    fields = lines[index].split()
    fields[-1] = format(float(fields[-1]) + bump, ".12g")
    lines[index] = " ".join(fields)
    market.write_text("\n".join(lines) + "\n")


def test_rates_only_market_risk_publishes_selected_source_calibration_and_role_swap(
        tmp_path):
    entry = _single_trade_case(tmp_path, "SWAP_EUR")
    entry = _configure_case(entry, "Y", "Y", "selected-calibration")
    output = entry.parent.parent / "Output/selected-calibration"
    assert main([str(entry)]) == 0

    calibration_path = output / "todaysmarketcalibration_rates_scoped.csv"
    cashflows_path = output / "todaysmarketcalibration_cashflows_rates_scoped.csv"
    coverage_path = output / "todaysmarketcalibration_coverage.json"
    with calibration_path.open(newline="") as stream:
        calibration = list(csv.DictReader(stream))
    coverage = json.loads(coverage_path.read_text())
    assert coverage["scope"].startswith("raw-source selected pricing-role")
    assert coverage["selected_curve_references"] == [
        "Yield/EUR/EUR1D", "Yield/EUR/EUR6M",
    ]
    assert {row["MarketObjectId"] for row in calibration} == {"EUR1D", "EUR6M"}
    quote_rows = [row for row in calibration
                  if row["MarketObjectId"] == "EUR6M"
                  and row["ResultKey2"] == "IR_SWAP/RATE/EUR/2D/6M/10Y"]
    assert {row["ResultId"] for row in quote_rows} >= {
        "time", "zeroRate", "discountFactor", "mdQuote", "calibrationError", "forwardRate",
    }
    assert {row["ResultValue"] for row in quote_rows if row["ResultId"] == "mdQuote"} == {"0.00694800"}
    helper_quote = next(row for row in coverage["curves"] if row["reference"] == "Yield/EUR/EUR6M")
    evidence = next(row for row in helper_quote["helper_quote_evidence"]
                    if row["quote_id"] == "IR_SWAP/RATE/EUR/2D/6M/10Y")
    assert evidence["pillar_date"] == "2026-02-09"
    assert evidence["market_quote"] == pytest.approx(0.006948, abs=1e-12)
    assert evidence["implied_quote"] == pytest.approx(evidence["market_quote"], abs=1e-10)
    with cashflows_path.open(newline="") as stream:
        helper_flows = [row for row in csv.DictReader(stream)
                        if row["MdLabel"] == "IR_SWAP/RATE/EUR/2D/6M/10Y"]
    assert helper_flows
    assert {row["LegNo"] for row in helper_flows} == {"0", "1"}
    assert any(float(row["Amount"]) > 0 for row in helper_flows)
    assert any(float(row["Amount"]) < 0 for row in helper_flows)
    assert not (output / "todaysmarketcalibration.csv").exists()
    assert not (output / "todaysmarketcalibration_cashflows.csv").exists()

    core_names = ("npv.csv", "flows.csv", "scenario.csv", "sensitivity.csv",
                  "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv",
                  "jacobi_inverse.csv", "sensitivity_config.csv")
    def selected_trade_reports():
        result = {}
        for name in ("npv.csv", "flows.csv", "sensitivity.csv", "parsensitivity.csv"):
            with (output / name).open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = [row for row in reader if row.get("#TradeId") == "SWAP_EUR"]
            result[name] = rows
        return result

    baseline_trade = selected_trade_reports()
    baseline_risk = next(
        row for row in csv.DictReader((output / "sensitivity.csv").open(newline=""))
        if row["#TradeId"] == "SWAP_EUR"
        and row["Factor_1"] == "IndexCurve/EUR-EURIBOR-6M/11/10Y"
        and not row["Factor_2"])
    assert baseline_risk["Delta"]

    # An alternate curve quote is a no-op for the selected 6M trade.
    _bump_market_quote(entry, "IR_SWAP/RATE/EUR/2D/3M/10Y")
    assert main([str(entry)]) == 0
    assert selected_trade_reports() == baseline_trade

    # The selected 6M mapping can be switched to the same configured 3M curve.
    _set_index_curve(entry, "EUR-EURIBOR-6M", "Yield/EUR/EUR3M")
    assert main([str(entry)]) == 0
    swapped = json.loads(coverage_path.read_text())
    assert swapped["selected_curve_references"] == [
        "Yield/EUR/EUR1D", "Yield/EUR/EUR3M",
    ]
    assert "EUR6M" not in {row["MarketObjectId"] for row in csv.DictReader(calibration_path.open(newline=""))}
    assert selected_trade_reports()["npv.csv"] != baseline_trade["npv.csv"]
    swapped_risk = next(
        row for row in csv.DictReader((output / "sensitivity.csv").open(newline=""))
        if row["#TradeId"] == "SWAP_EUR"
        and row["Factor_1"] == "IndexCurve/EUR-EURIBOR-6M/11/10Y"
        and not row["Factor_2"])
    assert swapped_risk["Base NPV"] != baseline_risk["Base NPV"]


def test_rates_only_two_swap_reports_preserve_per_trade_rows_from_shared_scenarios(
        tmp_path, monkeypatch):
    from ingot.adapters.risk_inputs import ore_market_risk_rates

    entry = _single_trade_case(tmp_path, "SWAP_EUR")
    source_portfolio = Path(__file__).resolve().parents[1] / "fixtures" / "ore_market_risk_credit" / "portfolio_parsensi.xml"
    selected = ET.parse(entry.parent / "portfolio_parsensi.xml")
    source = ET.parse(source_portfolio).getroot()
    selected_root = selected.getroot()
    selected_root.append(ET.fromstring(ET.tostring(
        next(row for row in source if row.get("id") == "SWAP_EUR_12Y"))))
    (entry.parent / "portfolio_parsensi.xml").write_bytes(
        ET.tostring(selected_root, encoding="utf-8", xml_declaration=True))

    calls = 0
    market_builds = {"source": 0, "sensitivity": 0}
    original_price = ore_market_risk_rates.price
    original_source_market = ore_market_risk_rates.build_market_from_snapshot
    original_sensitivity_market = ore_market_risk_rates.build_ore_sensitivity_market

    def counted_price(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_price(*args, **kwargs)

    def counted_source_market(*args, **kwargs):
        market_builds["source"] += 1
        return original_source_market(*args, **kwargs)

    def counted_sensitivity_market(*args, **kwargs):
        market_builds["sensitivity"] += 1
        return original_sensitivity_market(*args, **kwargs)

    monkeypatch.setattr(ore_market_risk_rates, "price", counted_price)
    monkeypatch.setattr(ore_market_risk_rates, "build_market_from_snapshot", counted_source_market)
    monkeypatch.setattr(ore_market_risk_rates, "build_ore_sensitivity_market", counted_sensitivity_market)
    combined = _configure_case(entry, "Y", "N", "two-swaps")
    assert main([str(combined)]) == 0
    combined_pricing_calls = calls
    combined_market_builds = dict(market_builds)
    assert combined_market_builds == {"source": 1, "sensitivity": 1}
    combined_output = entry.parent.parent / "Output/two-swaps"
    combined_rows = {}
    for filename, expected_count in (
            ("npv.csv", 2), ("flows.csv", 96), ("sensitivity.csv", 127),
            ("parsensitivity.csv", 24), ("scenario.csv", 2859),
            ("jacobi.csv", 869), ("jacobi_inverse.csv", 912)):
        with (combined_output / filename).open(newline="") as stream:
            combined_rows[filename] = list(csv.DictReader(stream))
        assert len(combined_rows[filename]) == expected_count, filename

    portfolio_path = entry.parent / "portfolio_parsensi.xml"
    original_portfolio = ET.parse(portfolio_path).getroot()
    report_names = ("npv.csv", "flows.csv", "sensitivity.csv", "parsensitivity.csv", "scenario.csv")
    matrix_names = ("scenario_par_rates.csv", "jacobi.csv", "jacobi_inverse.csv")
    for trade_id in ("SWAP_EUR", "SWAP_EUR_12Y"):
        portfolio = ET.fromstring(ET.tostring(original_portfolio))
        for row in list(portfolio):
            if row.get("id") != trade_id:
                portfolio.remove(row)
        portfolio_path.write_bytes(ET.tostring(portfolio, encoding="utf-8", xml_declaration=True))
        single = _configure_case(entry, "Y", "N", f"single-{trade_id}")
        calls = 0
        market_builds.update(source=0, sensitivity=0)
        assert main([str(single)]) == 0
        assert calls == combined_pricing_calls
        assert market_builds == combined_market_builds
        single_output = entry.parent.parent / "Output" / f"single-{trade_id}"
        for filename in report_names:
            with (single_output / filename).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            combined_trade = [row for row in combined_rows[filename]
                              if row.get("#TradeId") == trade_id]
            single_trade = [row for row in rows if row.get("#TradeId") == trade_id]
            assert combined_trade == single_trade, (trade_id, filename)
        for filename in matrix_names:
            assert (combined_output / filename).read_bytes() == (single_output / filename).read_bytes(), filename


def test_rates_only_three_swap_portfolio_is_rejected_before_replacing_outputs(tmp_path, capsys):
    entry = _single_trade_case(tmp_path, "SWAP_EUR")
    portfolio_path = entry.parent / "portfolio_parsensi.xml"
    portfolio = ET.parse(portfolio_path)
    source = ET.parse(Path(__file__).resolve().parents[1] /
                      "fixtures" / "ore_market_risk_credit" / "portfolio_parsensi.xml").getroot()
    template = next(row for row in source if row.get("id") == "SWAP_EUR_12Y")
    portfolio.getroot().append(ET.fromstring(ET.tostring(template)))
    duplicate = ET.fromstring(ET.tostring(template))
    duplicate.set("id", "SWAP_EUR_12Y_COPY")
    portfolio.getroot().append(duplicate)
    portfolio_path.write_bytes(ET.tostring(portfolio.getroot(), encoding="utf-8", xml_declaration=True))

    entry = _configure_case(entry, "Y", "N", "three-swaps")
    output = entry.parent.parent / "Output/three-swaps"
    output.mkdir(parents=True)
    prior = {
        "npv.csv": b"previous report generation\n",
        "ingot_original_report_manifest.json": b"previous manifest generation\n",
    }
    for name, contents in prior.items():
        (output / name).write_bytes(contents)

    assert main([str(entry)]) == 255
    assert "supports at most two ordinary swaps" in capsys.readouterr().out
    assert {path.name: path.read_bytes() for path in output.iterdir()} == prior

@pytest.mark.parametrize("failure", ["missing-helper", "changed-source"])
def test_selected_market_calibration_failure_keeps_prior_generation(
        tmp_path, monkeypatch, failure):
    entry = _configure_case(_single_trade_case(tmp_path, "SWAP_EUR"), "Y", "Y", "stable")
    assert main([str(entry)]) == 0
    output = entry.parent.parent / "Output/stable"
    prior = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}

    from ingot.adapters.report_inputs import source_calibration_reports as source_reports

    original = source_reports.build_source_calibration_evidence

    def fail_after_capture(paths, asof, role, selections):
        evidence, blockers = original(paths, asof, role, selections)
        if failure == "missing-helper":
            from dataclasses import replace
            selected = dict(evidence)
            reference = "Yield/EUR/EUR6M"
            selected[reference] = replace(
                selected[reference], cashflows=(), cashflow_blocker="missing selected helper ledger")
            return selected, blockers
        market = paths["marketDataFile"]
        text = market.read_text()
        market.write_text(text.replace(
            "20160205 IR_SWAP/RATE/EUR/2D/6M/10Y 0.006948",
            "20160205 IR_SWAP/RATE/EUR/2D/6M/10Y 0.007048", 1))
        return evidence, blockers

    monkeypatch.setattr(source_reports, "build_source_calibration_evidence", fail_after_capture)
    assert main([str(entry)]) == 255
    assert {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()} == prior


def test_rates_only_cli_preserves_ordinary_bytes_and_respects_calibration_toggle(rates_only_case):
    inputs = rates_only_case.parent
    for name, risk_active, toggle, exit_code in (
        ("ordinary", "N", "N", 0), ("combined", "Y", "N", 0), ("default", "Y", None, 0)
    ):
        entry = _configure_case(rates_only_case, risk_active, toggle, name)
        assert main([str(entry)]) == exit_code
        out = inputs.parent / "Output" / name
        if name == "ordinary":
            ordinary = {key: (out / key).read_bytes() for key in ("npv.csv", "flows.csv")}
            continue
        assert all((out / key).read_bytes() == value for key, value in ordinary.items())
        # All printed rows and headers of the pinned bf423b2b ORE reports.
        # Sort records so row ordering and platform line endings are immaterial.
        for filename, count, expected in (
            ("sensitivity.csv", 67, "fb502336c8f1957ac0e6899180233d47a086fc1b982994f1eeaaeaf34738eae3"),
            ("parsensitivity.csv", 11, "b05049980c990479b1cec728bc9287806036e5d4cbd8659a26f82344b61c1604"),
            ("scenario.csv", 1491, "ffe02570927a9429c69a8c883586208f0e02da4cb628ff707849788f69438725"),
        ):
            with (out / filename).open(newline="") as stream:
                header, *rows = csv.reader(stream)
            canonical = json.dumps([header, *sorted(rows)], separators=(",", ":")).encode()
            assert len(rows) == count and sha256(canonical).hexdigest() == expected, filename
        manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
        assert manifest["core_analytics_complete"] is True
        assert manifest["complete"] is True
        assert manifest["complete"] == all(a["status"] == "COMPLETE" for a in manifest["artifacts"]
                                          if a["requested"])
        calibration = next(a for a in manifest["artifacts"] if a["name"] == "market_calibration")
        assert calibration["status"] == ("COMPLETE" if toggle is None else "NOT_REQUESTED")
        assert calibration["requested"] == (toggle is None)
        if toggle is None:
            assert calibration["output_files"] == [
                "todaysmarketcalibration_rates_scoped.csv",
                "todaysmarketcalibration_cashflows_rates_scoped.csv",
                "todaysmarketcalibration_coverage.json",
            ]
            assert set(manifest["report_sha256"]) == {
                "npv.csv", "flows.csv", "scenario.csv", "sensitivity.csv",
                "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv",
                "jacobi_inverse.csv", "sensitivity_config.csv",
                "todaysmarketcalibration_rates_scoped.csv",
                "todaysmarketcalibration_cashflows_rates_scoped.csv",
                "todaysmarketcalibration_coverage.json",
            }
        else:
            assert calibration["output_files"] == []
            assert set(manifest["report_sha256"]) == {
                "npv.csv", "flows.csv", "scenario.csv", "sensitivity.csv",
                "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv",
                "jacobi_inverse.csv", "sensitivity_config.csv",
            }
        assert not (out / "todaysmarketcalibration.csv").exists()
        assert not (out / "todaysmarketcalibration_cashflows.csv").exists()
        assert (out / "jacobi.csv").exists()
        for filename, count in (("scenario_par_rates.csv", 80),
                                ("jacobi.csv", 869), ("jacobi_inverse.csv", 912),
                                ("sensitivity_config.csv", 436)):
            assert len((out / filename).read_text().splitlines()) == count + 1


def test_curve_config_override_is_consumed_by_supported_market_risk_rates_scope(
        rates_only_case):
    from ingot.adapters.ore_input import resolve_pricing_request
    from ingot.adapters.ore_market_snapshot import load_market_snapshot

    entry = rates_only_case
    assert main([str(entry)]) == 0
    output = entry.parent.parent / "Output/Sensi"
    filenames = ("npv.csv", "flows.csv", "scenario.csv", "sensitivity.csv",
                 "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv",
                 "jacobi_inverse.csv", "sensitivity_config.csv",
                 "todaysmarketcalibration_rates_scoped.csv",
                 "todaysmarketcalibration_cashflows_rates_scoped.csv",
                 "todaysmarketcalibration_coverage.json")

    def generation():
        reports = {name: (output / name).read_bytes() for name in filenames}
        manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
        assert manifest["core_analytics_complete"] is True
        assert manifest["complete"] is False
        assert manifest["report_sha256"] == {
            name: sha256(data).hexdigest() for name, data in reports.items()
        }
        calibration = next(a for a in manifest["artifacts"] if a["name"] == "market_calibration")
        assert calibration["requested"] is True
        assert calibration["status"] == "COMPLETE"
        assert calibration["output_files"] == [
            "todaysmarketcalibration_rates_scoped.csv",
            "todaysmarketcalibration_cashflows_rates_scoped.csv",
            "todaysmarketcalibration_coverage.json",
        ]
        assert not (output / "todaysmarketcalibration.csv").exists()
        assert not (output / "todaysmarketcalibration_cashflows.csv").exists()
        return reports, manifest

    baseline, _ = generation()
    for name, count in (("scenario.csv", 1491), ("sensitivity.csv", 67),
                        ("parsensitivity.csv", 11)):
        assert len((output / name).read_text().splitlines()) == count + 1
    # This exact supported EUR1D OIS quote removal is a positive native control:
    # it leaves native NPV flat but changes all risk-facing curve consumers.
    override = _override_curve(entry, "EUR1D", omit_quote="IR_SWAP/RATE/EUR/2D/1D/1Y")
    request, _ = resolve_pricing_request(
        entry, analytic_scope=frozenset({"npv", "cashflow"}))
    snapshot = load_market_snapshot(request)
    override_hash = sha256(override.read_bytes()).hexdigest()
    assert request.curve_config_override_file == override.resolve()
    assert request.curve_config_override_sha256 == override_hash
    assert snapshot.source_sha256["curve_config_override_file"] == override_hash
    assert main([str(entry)]) == 0
    live, _ = generation()
    assert live["npv.csv"] != baseline["npv.csv"]  # tiny numerical zero changes sign only
    for name in ("flows.csv", "scenario.csv", "sensitivity.csv", "parsensitivity.csv",
                 "scenario_par_rates.csv"):
        assert live[name] != baseline[name], name
    # These are the native bf423b2b quote-removal output hashes.
    for name, expected in {
        "scenario.csv": "60919da42c81307d831c6bfbc6381a2b49f28c935b5d8fc2fbea5278d5453b24",
        "sensitivity.csv": "df09360ec9f0287892b6b434add162ecf4f44a2791c8c13efacbef76731a7b14",
        "parsensitivity.csv": "b301884836f5ebc537e846c60397f98de65675373ae5e050b9407ec4b90fd6cc",
    }.items():
        assert sha256(live[name]).hexdigest() == expected

    # Restore the baseline in the same destination, proving the override is
    # reversible and a prior generation is replaced cleanly.
    _clear_curve_override(entry)
    assert main([str(entry)]) == 0
    restored, _ = generation()
    for name in filenames:
        if name == "todaysmarketcalibration_coverage.json":
            before = json.loads(baseline[name])
            after = json.loads(restored[name])
            assert {key: value for key, value in before.items() if key != "source_sha256"} == {
                key: value for key, value in after.items() if key != "source_sha256"
            }
            assert {key: value for key, value in before["source_sha256"].items()
                    if key != "oreXml"} == {
                key: value for key, value in after["source_sha256"].items()
                if key != "oreXml"
            }
            assert after["source_sha256"]["oreXml"] == sha256(entry.read_bytes()).hexdigest()
        else:
            assert restored[name] == baseline[name], name


def test_curve_config_override_market_risk_rejects_unsupported_interpolation_before_publish(
        rates_only_case, capsys):
    entry = rates_only_case
    assert main([str(entry)]) == 0
    output = entry.parent.parent / "Output/Sensi"
    prior = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    _override_curve(entry, "EUR1D", interpolation="Linear")
    assert main([str(entry)]) == 255
    assert "unsupported Discount/Linear interpolation" in capsys.readouterr().out
    assert {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()} == prior


@pytest.mark.parametrize(("curve_id", "omit_quote", "override_id"), [
    ("GBP1D", "IR_SWAP/RATE/GBP/0D/1D/1W", None),
    ("EUR1D", "IR_SWAP/RATE/EUR/2D/1D/1Y", "EUR1D_UNUSED"),
])
def test_curve_config_override_market_risk_unselected_and_unmatched_fallback(
        rates_only_case, curve_id, omit_quote, override_id):
    entry = rates_only_case
    assert main([str(entry)]) == 0
    output = entry.parent.parent / "Output/Sensi"
    # The active curves analytic omits outputTodaysMarketCalibration. ORE's
    # native default is Y, so the selected-source calibration bundle is part
    # of this request and must be included in the publication inventory.
    financial_filenames = ("npv.csv", "flows.csv", "scenario.csv", "sensitivity.csv",
                           "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv",
                           "jacobi_inverse.csv", "sensitivity_config.csv")
    calibration_filenames = (
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv",
        "todaysmarketcalibration_coverage.json",
    )
    filenames = (*financial_filenames, *calibration_filenames)
    baseline = {name: (output / name).read_bytes() for name in filenames}
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert set(manifest["report_sha256"]) == set(filenames)
    assert manifest["report_sha256"] == {
        name: sha256(data).hexdigest() for name, data in baseline.items()
    }
    calibration = next(a for a in manifest["artifacts"] if a["name"] == "market_calibration")
    assert calibration["requested"] is True
    assert calibration["status"] == "COMPLETE"
    assert calibration["output_files"] == list(calibration_filenames)
    baseline_coverage = json.loads(baseline[calibration_filenames[-1]])
    _override_curve(entry, curve_id, omit_quote=omit_quote, override_id=override_id)
    assert main([str(entry)]) == 0
    current = {name: (output / name).read_bytes() for name in filenames}
    assert {name: current[name] for name in financial_filenames} == {
        name: baseline[name] for name in financial_filenames
    }
    # An unselected or unmatched override cannot change the selected helper
    # calibration values. Its ORE entrypoint digest is expected to change in
    # coverage because Setup now binds the override source.
    for name in calibration_filenames[:2]:
        assert current[name] == baseline[name]
    current_coverage = json.loads(current[calibration_filenames[-1]])
    assert {**baseline_coverage, "source_sha256": current_coverage["source_sha256"]} == current_coverage
    assert current_coverage["selected_curve_references"] == baseline_coverage["selected_curve_references"]
    assert current_coverage["source_sha256"]["oreXml"] == sha256(entry.read_bytes()).hexdigest()
    current_manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert set(current_manifest["report_sha256"]) == set(filenames)
    assert current_manifest["report_sha256"] == {
        name: sha256(data).hexdigest() for name, data in current.items()
    }
    calibration = next(a for a in current_manifest["artifacts"] if a["name"] == "market_calibration")
    assert calibration["requested"] is True
    assert calibration["status"] == "COMPLETE"
    assert calibration["output_files"] == list(calibration_filenames)


def _select_linear_zero(entry, destination):
    root = ET.parse(entry)
    root.find("./Setup/Parameter[@name='outputPath']").text = f"Output/{destination}"
    risk = root.find("./Analytics/Analytic[@type='sensitivity']")
    risk.find("Parameter[@name='active']").text = "Y"
    curves = root.find("./Analytics/Analytic[@type='curves']")
    curves.find("Parameter[@name='active']").text = "N"
    existing = curves.find("Parameter[@name='outputTodaysMarketCalibration']")
    if existing is None:
        ET.SubElement(curves, "Parameter", name="outputTodaysMarketCalibration").text = "N"
    else:
        existing.text = "N"
    simulation_file = risk.find("Parameter[@name='marketConfigFile']").text
    simulation = entry.parent / simulation_file
    simulation_tree = ET.parse(simulation)
    interpolation = simulation_tree.find("./Market/YieldCurves/Configuration/Interpolation")
    assert interpolation is not None
    interpolation.text = "LinearZero"
    simulation_tree.write(simulation)
    path = entry.with_name(f"{destination}.xml")
    root.write(path)
    return path


def test_rates_only_linear_zero_cli_is_grid_bounded_and_complete(rates_only_case):
    entry = _select_linear_zero(rates_only_case, "linear-zero")
    assert main([str(entry)]) == 0
    out = entry.parent.parent / "Output/linear-zero"
    manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"] and manifest["complete"]
    for filename, count in (("scenario.csv", 1491), ("sensitivity.csv", 67),
                            ("parsensitivity.csv", 11), ("scenario_par_rates.csv", 80),
                            ("jacobi.csv", 869), ("jacobi_inverse.csv", 912),
                            ("sensitivity_config.csv", 436)):
        assert len((out / filename).read_text().splitlines()) == count + 1


def test_rates_only_par_off_does_not_publish_native_ignored_jacobian(rates_only_case):
    entry = _configure_case(rates_only_case, "Y", "N", "par-off-jacobian")
    tree = ET.parse(entry)
    risk = tree.getroot().find("./Analytics/Analytic[@type='sensitivity']")
    risk.find("Parameter[@name='parSensitivity']").text = "N"
    align = risk.find("Parameter[@name='alignPillars']")
    if align is None:
        align = ET.SubElement(risk, "Parameter", name="alignPillars")
    align.text = "Y"
    risk.find("Parameter[@name='outputJacobi']").text = "Y"
    tree.write(entry)

    assert main([str(entry)]) == 0
    out = entry.parent.parent / "Output/par-off-jacobian"
    assert (out / "sensitivity.csv").is_file()
    assert (out / "scenario.csv").is_file()
    assert len((out / "sensitivity.csv").read_text().splitlines()) == 68
    assert len((out / "scenario.csv").read_text().splitlines()) == 1492
    assert len((out / "sensitivity_config.csv").read_text().splitlines()) == 437
    assert sha256((out / "sensitivity.csv").read_bytes()).hexdigest() == (
        "c9997c2440cc35bae8648ab3e965bbe6f80e1018d75dca499c013231fe5ce409"
    )
    assert sha256((out / "scenario.csv").read_bytes()).hexdigest() == (
        "b1f1c05e3920373930217a7c62c52fe30e68d6a49bf867d5548e132bcb75001f"
    )
    assert sha256((out / "sensitivity_config.csv").read_bytes()).hexdigest() == (
        "43bd74562b428d2385f9674ed6ec4a601115f16ec42e11791c2435421caa5bcf"
    )
    assert not (out / "parsensitivity.csv").exists()
    assert not (out / "scenario_par_rates.csv").exists()
    assert not (out / "jacobi.csv").exists()
    assert not (out / "jacobi_inverse.csv").exists()
    manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["core_analytics_complete"] is True


def _no_par_aligned(entry):
    tree = ET.parse(entry)
    risk = tree.getroot().find("./Analytics/Analytic[@type='sensitivity']")
    risk.find("Parameter[@name='parSensitivity']").text = "N"
    align = risk.find("Parameter[@name='alignPillars']")
    if align is None:
        align = ET.SubElement(risk, "Parameter", name="alignPillars")
    align.text = "Y"
    risk.find("Parameter[@name='outputJacobi']").text = "Y"
    tree.write(entry)


def test_rates_only_markets_sensitivity_selector_is_inert(rates_only_case):
    original = _configure_case(rates_only_case, "Y", "N", "selector-original")
    alternate = _configure_case(rates_only_case, "Y", "N", "selector-alternate")
    _no_par_aligned(original)
    _no_par_aligned(alternate)
    selector = ET.parse(alternate)
    selector.getroot().find("./Markets/Parameter[@name='sensitivity']").text = "collateral_inccy"
    selector.write(alternate)

    assert main([str(original)]) == 0
    assert main([str(alternate)]) == 0
    left = original.parent.parent / "Output/selector-original"
    right = alternate.parent.parent / "Output/selector-alternate"
    for filename in ("npv.csv", "flows.csv", "sensitivity.csv", "scenario.csv",
                     "sensitivity_config.csv"):
        assert (left / filename).read_bytes() == (right / filename).read_bytes(), filename
    assert not any((right / filename).exists() for filename in (
        "parsensitivity.csv", "scenario_par_rates.csv", "jacobi.csv", "jacobi_inverse.csv"))


def test_rates_only_sensitivity_market_config_moves_risk_not_ordinary_reports(rates_only_case):
    original = _configure_case(rates_only_case, "Y", "N", "sensitivity-market-original")
    alternate = _configure_case(rates_only_case, "Y", "N", "sensitivity-market-alternate")
    _no_par_aligned(original)
    _no_par_aligned(alternate)

    alt_market = alternate.parent / "simulation-linear-zero.xml"
    market_tree = ET.parse(alternate.parent / "simulation.xml")
    interpolation = market_tree.getroot().find("./Market/YieldCurves/Configuration/Interpolation")
    assert interpolation is not None and interpolation.text == "LogLinear"
    interpolation.text = "LinearZero"
    market_tree.write(alt_market)
    alternate_tree = ET.parse(alternate)
    alternate_tree.getroot().find(
        "./Analytics/Analytic[@type='sensitivity']/Parameter[@name='marketConfigFile']"
    ).text = alt_market.name
    alternate_tree.write(alternate)

    assert main([str(original)]) == 0
    assert main([str(alternate)]) == 0
    left = original.parent.parent / "Output/sensitivity-market-original"
    right = alternate.parent.parent / "Output/sensitivity-market-alternate"
    for filename in ("npv.csv", "flows.csv"):
        assert (left / filename).read_bytes() == (right / filename).read_bytes(), filename
    for filename, count in (("sensitivity.csv", 67), ("scenario.csv", 1491),
                            ("sensitivity_config.csv", 436)):
        assert len((left / filename).read_text().splitlines()) == count + 1
        assert len((right / filename).read_text().splitlines()) == count + 1
    assert (left / "sensitivity.csv").read_bytes() != (right / "sensitivity.csv").read_bytes()
    assert (left / "scenario.csv").read_bytes() != (right / "scenario.csv").read_bytes()
    assert (left / "sensitivity_config.csv").read_bytes() == (right / "sensitivity_config.csv").read_bytes()


def test_rates_only_unaligned_par_request_remains_incomplete(rates_only_case):
    entry = _configure_case(rates_only_case, "Y", "N", "unaligned-par")
    tree = ET.parse(entry)
    risk = tree.getroot().find("./Analytics/Analytic[@type='sensitivity']")
    risk.find("Parameter[@name='parSensitivity']").text = "Y"
    align = risk.find("Parameter[@name='alignPillars']")
    if align is None:
        align = ET.SubElement(risk, "Parameter", name="alignPillars")
    align.text = "N"
    tree.write(entry)

    assert main([str(entry)]) == 255
    out = entry.parent.parent / "Output/unaligned-par"
    manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False


def test_rates_only_linear_zero_out_of_grid_refuses_before_replacing_outputs(rates_only_case, capsys):
    entry = _select_linear_zero(rates_only_case, "linear-zero-out-of-grid")
    tree = ET.parse(entry)
    portfolio_name = tree.find("./Setup/Parameter[@name='portfolioFile']").text
    portfolio = ET.parse(entry.parent / portfolio_name)
    for node in portfolio.findall(".//EndDate"):
        node.text = "20500209"
    portfolio.write(entry.parent / portfolio_name)
    out = entry.parent.parent / "Output/linear-zero-out-of-grid"
    out.mkdir(parents=True)
    (out / "npv.csv").write_bytes(b"previous report\n")
    (out / "owner.txt").write_bytes(b"previous generation\n")
    before = {path.name: path.read_bytes() for path in out.iterdir()}

    assert main([str(entry)]) != 0
    assert "grid-bounded LinearZero request needs a cashflow date beyond a configured curve node" in capsys.readouterr().out
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_linear_zero_rejects_later_default_block_without_tenors_before_replacing_outputs(
    rates_only_case, capsys,
):
    entry = _configure_case(rates_only_case, "Y", "N", "linear-zero-missing-default-tenors")
    risk = ET.parse(entry).getroot().find("./Analytics/Analytic[@type='sensitivity']")
    simulation_path = entry.parent / risk.findtext("./Parameter[@name='marketConfigFile']")
    simulation = ET.parse(simulation_path)
    yield_curves = simulation.find("./Market/YieldCurves")
    first_default = yield_curves.find("./Configuration")
    assert first_default is not None and first_default.find("./Tenors") is not None
    later_default = ET.SubElement(yield_curves, "Configuration")
    ET.SubElement(later_default, "Interpolation").text = "LinearZero"
    simulation.write(simulation_path)

    out = entry.parent.parent / "Output/linear-zero-missing-default-tenors"
    out.mkdir(parents=True)
    (out / "npv.csv").write_bytes(b"previous report\n")
    (out / "owner.txt").write_bytes(b"previous generation\n")
    before = {path.name: path.read_bytes() for path in out.iterdir()}

    assert main([str(entry)]) == 255
    assert "each default ORE simulation curve configuration requires Tenors" in capsys.readouterr().out
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_mixed_and_fx_requests_keep_the_existing_market_risk_owner(monkeypatch, tmp_path):
    from ingot.adapters.original_cli_source import _portfolio_types
    from ingot.adapters.report_inputs import market_risk_cli, market_risk_rates_only_cli
    from ingot.errors import UnsupportedInputError

    entry = tmp_path / "ore.xml"
    entry.write_text("<ORE/>")
    expected = object()
    monkeypatch.setattr(market_risk_cli, "build_market_risk_cli_reports", lambda _: expected)
    monkeypatch.setattr(_portfolio_types.__module__ + "._portfolio_types", lambda *_: ("swap", "fxforward"))
    assert market_risk_rates_only_cli.build_market_risk_reports(entry) is expected

    def missing_fx(_):
        raise UnsupportedInputError("missing FX spot quote")

    monkeypatch.setattr(market_risk_cli, "build_market_risk_cli_reports", missing_fx)
    monkeypatch.setattr(_portfolio_types.__module__ + "._portfolio_types", lambda *_: ("fxforward",))
    with pytest.raises(UnsupportedInputError, match="missing FX spot quote"):
        market_risk_rates_only_cli.build_market_risk_reports(entry)


def test_rates_closure_refuses_cross_selector_outside_selected_market(tmp_path):
    from types import SimpleNamespace
    from ingot.adapters.report_inputs.market_risk_rates_only_cli import _supported_rate_closure

    config = tmp_path / "sensitivity.xml"
    config.write_text("""
    <SensitivityAnalysis>
        <DiscountCurves><DiscountCurve ccy="EUR"/></DiscountCurves>
        <IndexCurves><IndexCurve index="EUR-EURIBOR-6M"/></IndexCurves>
        <CrossGammaFilter><Pair>DiscountCurve/EUR,FXSpot/EURUSD</Pair></CrossGammaFilter>
    </SensitivityAnalysis>
    """)
    shifts = [
        SimpleNamespace(key=SimpleNamespace(kind="DISCOUNT_CURVE", qualifier="EUR")),
        SimpleNamespace(key=SimpleNamespace(kind="INDEX_CURVE", qualifier="EUR-EURIBOR-6M")),
    ]
    assert not _supported_rate_closure(config, "EUR", shifts)


def test_selected_curve_algebra_refuses_before_replacing_any_outputs(rates_only_case, capsys):
    entry = _configure_case(rates_only_case, "Y", "N", "guard")
    market = entry.with_name("simulation.xml")
    root = ET.parse(market)
    algebra = ET.SubElement(root.find("Market"), "CurveAlgebra")
    algebra.append(ET.fromstring(
        "<Curve><Key>DiscountCurve/EUR</Key><Operation><Type>Spreaded</Type><Arguments>"
        "<Argument>IndexCurve/EUR-EURIBOR-6M,-0.40</Argument></Arguments></Operation></Curve>"
    ))
    root.write(market)
    output = entry.parent.parent / "Output/guard"
    for existing in (False, True):
        if existing:
            output.mkdir(parents=True)
            (output / "npv.csv").write_bytes(b"previous pricing")
            (output / "ingot_original_report_manifest.json").write_bytes(b"previous generation")
        before = {p.name: p.read_bytes() for p in output.glob("*")}
        assert main([str(entry)]) != 0
        assert "active CurveAlgebra" in capsys.readouterr().out
        assert output.exists() == existing
        assert {p.name: p.read_bytes() for p in output.glob("*")} == before


def _keyed_rows(path, keys):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[k] for k in keys): row for row in rows}
    assert len(keyed) == len(rows), path
    return keyed


@pytest.mark.skipif(not os.environ.get("INGOT_RATES_ONLY_ORE_REPORTS"),
                    reason="requires the pinned one-swap ORE reference reports and installed wheel")
def test_installed_rates_only_cli_against_pinned_reports(rates_only_case):
    """Point INGOT_RATES_ONLY_ORE_REPORTS at the public one-swap native Output/Sensi."""
    oracle = Path(os.environ["INGOT_RATES_ONLY_ORE_REPORTS"])
    cli = Path(sys.executable).with_name("ingot")
    case = rates_only_case.parent.parent
    standard_reports = {
        "flows.csv", "jacobi.csv", "jacobi_inverse.csv", "npv.csv",
        "parsensitivity.csv", "scenario.csv", "scenario_par_rates.csv",
        "sensitivity.csv", "sensitivity_config.csv",
    }
    calibration_reports = {
        "todaysmarketcalibration_rates_scoped.csv",
        "todaysmarketcalibration_cashflows_rates_scoped.csv",
        "todaysmarketcalibration_coverage.json",
    }
    ordinary = {}
    for name, risk, flag in (("ordinary", "N", "N"), ("off", "Y", "N"), ("default", "Y", None)):
        entry = _configure_case(rates_only_case, risk, flag, name)
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        subprocess.run([cli, entry.relative_to(case)], cwd=case, env=env, check=True)
        out = case / "Output" / name
        pricing = {f: (out / f).read_bytes() for f in ("npv.csv", "flows.csv")}
        if name == "ordinary":
            ordinary = pricing
            continue
        assert ordinary == pricing
        rows = _keyed_rows(out / "flows.csv", ("#TradeId", "LegNo", "CashflowNo", "PayDate", "FlowType"))
        assert len(rows) == 60
        manifest = json.loads((out / "ingot_original_report_manifest.json").read_text())
        assert manifest["core_analytics_complete"] and manifest["complete"] is True
        expected_reports = standard_reports if flag == "N" else standard_reports | calibration_reports
        reported_names = {
            filename for artifact in manifest["artifacts"]
            for filename in artifact.get("output_files", ())
        }
        assert reported_names == expected_reports
        assert set(manifest["report_sha256"]) == expected_reports
        assert manifest["report_sha256"] == {
            filename: sha256((out / filename).read_bytes()).hexdigest()
            for filename in expected_reports
        }
        for filename, keys, count in (
            ("scenario.csv", ("#TradeId", "Factor", "Up/Down"), 1491),
            ("sensitivity.csv", ("#TradeId", "Factor_1", "Factor_2"), 67),
            ("parsensitivity.csv", ("#TradeId", "Factor_1", "Factor_2"), 11),
            ("scenario_par_rates.csv", ("#ParKey",), 80),
            ("sensitivity_config.csv", ("#Key",), 436),
        ):
            actual = _keyed_rows(out / filename, keys)
            assert len(actual) == count and actual == _keyed_rows(oracle / filename, keys)
        for filename, keys, field, count, tolerance in (
            ("jacobi.csv", ("#ParFactor", "RawFactor"), "ParSensitivity", 869, 5e-12),
            ("jacobi_inverse.csv", ("#RawFactor(z)", "ParFactor(c)"), "dz/dc", 912, 2e-9),
        ):
            reference, actual = (_keyed_rows(d / filename, keys) for d in (oracle, out))
            assert len(actual) == count and actual.keys() == reference.keys()
            assert max(abs(float(row[field]) - float(reference[k][field])) for k, row in actual.items()) < tolerance


@pytest.mark.parametrize("missing, diagnostic", [
    ("configuration", "active sensitivity configuration does not exist"),
    ("market role", "requires a resolved sensitivity selector"),
])
def test_missing_sensitivity_input_is_inert_until_selected(rates_only_case, capsys, missing, diagnostic):
    for active in ("N", "Y"):
        entry = _configure_case(rates_only_case, active, "N", "missing-config")
        tree = ET.parse(entry)
        if missing == "configuration":
            risk = tree.find("./Analytics/Analytic[@type='sensitivity']")
            risk.find("./Parameter[@name='sensitivityConfigFile']").text = "absent.xml"
        else:
            markets = tree.find("./Markets")
            markets.remove(markets.find("./Parameter[@name='sensitivity']"))
        tree.write(entry)
        output = entry.parent.parent / "Output/missing-config"
        if active == "N":
            assert main([str(entry)]) == 0
            assert (output / "npv.csv").is_file()
            (output / "ingot_original_report_manifest.json").write_bytes(b"previous generation")
            previous = {p.name: p.read_bytes() for p in output.iterdir()}
        else:
            assert main([str(entry)]) == 255
            assert diagnostic in capsys.readouterr().out
            assert {p.name: p.read_bytes() for p in output.iterdir()} == previous


@pytest.mark.parametrize("par", [False, True])
def test_market_risk_batch_holds_asof_and_restores_caller_date_on_failure(rates_only_case, monkeypatch, par):
    from datetime import date

    import QuantLib as ql

    from ingot.adapters.risk_inputs import ore_market_risk_rates as rates
    from ingot.adapters.risk_inputs.market_risk_scope import reprice_market_risk_rates_scope

    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    caller_date = ql.Date(18, 3, 2025)
    scenario_date = ql.Date(5, 2, 2016)
    assert caller_date != scenario_date
    seam = "extract_par_jacobian" if par else "reprice_factor_sensitivities"

    class ExpectedFailure(Exception):
        pass

    def fail_inside_batch(*args, **kwargs):
        assert settings.evaluationDate == scenario_date
        with rates._scenario_evaluation_date(date(2016, 2, 6)):
            assert settings.evaluationDate == ql.Date(6, 2, 2016)
        assert settings.evaluationDate == scenario_date
        raise ExpectedFailure

    entry = rates_only_case
    tree = ET.parse(entry)
    risk = tree.find("./Analytics/Analytic[@type='sensitivity']")
    risk.find("./Parameter[@name='parSensitivity']").text = "Y" if par else "N"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    monkeypatch.setattr(rates, seam, fail_inside_batch)
    try:
        settings.evaluationDate = caller_date
        with pytest.raises(ExpectedFailure):
            reprice_market_risk_rates_scope(entry, trade_ids=("SWAP_EUR",), include_cross_dependencies=True)
        assert settings.evaluationDate == caller_date
    finally:
        settings.evaluationDate = previous


def test_rates_only_cli_reports_configured_credit_inventory_without_credit_trades(rates_only_case):
    """Even an IRS-only request reports the selected default-curve factors."""
    entry = _configure_case(rates_only_case, "Y", "N", "credit-inventory")
    _no_par_aligned(entry)

    assert main([str(entry)]) == 0
    out = entry.parent.parent / "Output/credit-inventory"
    with (out / "sensitivity_config.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    # All three configured CPTY curves have the same flat 1% source hazard.
    # They are present in the risk factor inventory even though no CDS is in
    # the portfolio. Changing the indexed HazardRate reader must not silently
    # lose these factors or substitute zero hazard.
    for name in ("CPTY_1", "CPTY_2", "CPTY_3"):
        selected = [r for r in rows if r["#Key"].startswith(f"SurvivalProbability/{name}/")]
        tenors = ("6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y")
        assert selected == [
            {"#Key": f"SurvivalProbability/{name}/{i}",
             "Factor": f"SurvivalProbability/{name}/{i}/{tenor}",
             "BaseValue": "0.01000000", "ShiftSize": "0.00010000"}
            for i, tenor in enumerate(tenors)
        ]
    receipt = json.loads((out / "ingot_original_report_manifest.json").read_text())
    assert receipt["complete"] and receipt["core_analytics_complete"]
