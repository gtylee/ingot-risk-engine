"""Original Example 51 through ordinary ore.xml contract and report route."""

from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
from datetime import date
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
import csv
import subprocess
import sys
from types import SimpleNamespace

import QuantLib as ql
from copy import deepcopy
from shutil import copy2
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_swap_request import (requires_fixing_aware_swap_contract,
                                             read_configured_eur_swap_request)
from ingot.engine import run
from ingot.adapters.ore_swap_pricing import (
    ConfiguredEurSwapPricingResult, _source_digest, price_configured_eur_swaps,
)
from ingot.reports.ore_swap import render_ore_swap_reports
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS
from ingot.adapters.ore_eur_swap_curves import build_eur_swap_curve_closure


CASE = NATIVE_ROOT / 'Examples/Legacy/Example_51'
ORE = CASE / "Input/ore.xml"
RAW_DIGEST = "f658a50a81789f18c8f3578fee8e8c8732342aa1296aa74a1dfeca1e502f06ca"


@pytest.fixture(scope="module")
def result():
    if not ORE.is_file():
        pytest.skip("pinned original Example 51 is unavailable")
    assert sha256(ORE.read_bytes()).hexdigest() == RAW_DIGEST
    return price_configured_eur_swaps(ORE)


def test_ordinary_contract_and_two_original_npvs(result):
    assert requires_fixing_aware_swap_contract(ORE)
    assert len(result.coupons) == 320
    assert sum(not coupon.settled for coupon in result.coupons) == 308
    assert dict(result.npvs) == pytest.approx({
        "Swap_Euribor": -376743.838717, "Swap_OIS": 282678.044902}, abs=1e-6)
    assert all(coupon.signed_npv == 0 for coupon in result.coupons if coupon.settled)
    assert result.request.asof == date(2016, 2, 5)


def test_ordinary_engine_routes_without_writing_original_output(monkeypatch, result):
    captured = {}
    def capture(value, output_dir, reports, *, root):
        captured.update(value=value, output_dir=output_dir, reports=reports, root=root)
    monkeypatch.setattr("ingot.engine.write_setup_formatted_reports", capture)
    routed = run(ORE)
    assert routed.npvs == result.npvs
    assert captured["output_dir"] == CASE / "Output"
    assert captured["reports"] == {"npv": "npv.csv", "cashflow": "flows.csv"}
    assert captured["root"].tag == "ORE"


def test_report_schema_payment_filter_and_source_columns(result):
    rendered = render_ore_swap_reports(result)
    npv = list(csv.DictReader(StringIO(rendered["npv"])))
    flows = list(csv.DictReader(StringIO(rendered["cashflow"])))
    assert tuple(npv[0]) == NPV_COLUMNS
    assert tuple(flows[0]) == FLOW_COLUMNS
    assert len(npv) == 2 and len(flows) == 308
    assert {int(row["LegNo"]) for row in flows} == {0, 1}
    assert all(row["PayDate"] > "2016-02-05" for row in flows)
    assert any(row["AccruedAmount"] not in ("0", "0.0000", "#N/A") for row in flows)
    assert all(row["DiscountFactor"] != "#N/A" and row["PresentValue"] != "#N/A"
               for row in flows)
    assert sha256(ORE.read_bytes()).hexdigest() == RAW_DIGEST


def test_original_recorded_output_has_no_unexplained_mismatches(result):
    rendered = render_ore_swap_reports(result)
    for analytic, filename in (("npv", "npv.csv"), ("cashflow", "flows.csv")):
        actual = list(csv.DictReader(StringIO(rendered[analytic])))
        expected = list(csv.DictReader((RECORDED_EXAMPLES / "Legacy/Example_51/ExpectedOutput" / filename).open()))
        assert len(actual) == len(expected)
        mismatches = []
        for number, (left, right) in enumerate(zip(actual, expected)):
            for column, value in right.items():
                if left[column] == value:
                    continue
                try:
                    if abs(float(left[column]) - float(value)) <= 1e-8:
                        continue
                except ValueError:
                    pass
                mismatches.append((number, column, left[column], value))
        assert not mismatches


def _copied_ore(tmp_path):
    folder = tmp_path / "case" / "Input"
    folder.mkdir(parents=True)
    copy2(CASE / "Input/portfolio_swap.xml", folder / "portfolio_swap.xml")
    shared = CASE.parents[1] / "Input"
    raw = ORE.read_text().replace("../../../Input/", str(shared) + "/")
    destination = folder / "ore.xml"
    destination.write_text(raw)
    return destination


def _alternate_config_ore(tmp_path):
    """Create the same supported economics under different source config IDs."""
    folder = tmp_path / "alternate" / "Input"
    folder.mkdir(parents=True)
    shared = CASE.parents[1] / "Input"
    names = ("curveconfig.xml", "conventions.xml", "market_20160205.txt",
             "todaysmarket.xml", "fixings_20160205.txt", "pricingengine.xml")
    for name in names:
        copy2(shared / name, folder / name)
    copy2(CASE / "Input/portfolio_swap.xml", folder / "portfolio_swap.xml")

    market_path = folder / "todaysmarket.xml"
    market = ET.parse(market_path).getroot()
    configuration = deepcopy(market.find("./Configuration[@id='default']"))
    configuration.set("id", "pricing_alt")
    configuration.find("DiscountingCurvesId").text = "discount_alt"
    configuration.find("YieldCurvesId").text = "discount_alt"
    configuration.find("IndexForwardingCurvesId").text = "forward_alt"
    market.append(configuration)

    discount = deepcopy(market.find("./DiscountingCurves[@id='xois_eur']"))
    discount.set("id", "discount_alt")
    for node in discount.findall("DiscountingCurve"):
        if node.get("currency", "").upper() == "EUR":
            node.text = "Yield/EUR/ALT_DISC"
    market.append(discount)

    forwarding = deepcopy(market.find("./IndexForwardingCurves[@id='default']"))
    forwarding.set("id", "forward_alt")
    for node in forwarding.findall("Index"):
        if node.get("name", "").upper() == "EUR-EURIBOR-6M":
            node.text = "Yield/EUR/ALT_FWD"
        elif node.get("name", "").upper() == "EUR-EONIA":
            node.text = "Yield/EUR/ALT_DISC"
    market.append(forwarding)
    market_path.write_bytes(ET.tostring(market, encoding="utf-8", xml_declaration=True))

    curve_path = folder / "curveconfig.xml"
    curves = ET.parse(curve_path).getroot()
    selected = {}
    for curve in curves.findall("./YieldCurves/YieldCurve"):
        curve_id = curve.findtext("CurveId")
        if curve_id in {"EUR1D", "EUR6M"}:
            selected[curve_id] = curve
            curve.find("CurveId").text = {"EUR1D": "ALT_DISC", "EUR6M": "ALT_FWD"}[curve_id]
    for curve in selected.values():
        rename = {"EUR1D": "ALT_DISC", "EUR6M": "ALT_FWD"}
        for node in curve.iter():
            if node.tag in {"DiscountCurve", "ProjectionCurve"} and (node.text or "").strip() in rename:
                node.text = rename[node.text.strip()]
    curve_path.write_bytes(ET.tostring(curves, encoding="utf-8", xml_declaration=True))

    ore = ET.parse(ORE).getroot()
    for parameter in ore.findall("./Setup/Parameter"):
        if parameter.get("name") in {"curveConfigFile", "conventionsFile", "marketDataFile",
                                     "marketConfigFile", "fixingDataFile", "pricingEnginesFile",
                                     "portfolioFile"}:
            parameter.text = Path(parameter.text).name
    for parameter in ore.findall("./Markets/Parameter"):
        if parameter.get("name") == "pricing":
            parameter.text = "pricing_alt"
    destination = folder / "ore.xml"
    destination.write_bytes(ET.tostring(ore, encoding="utf-8", xml_declaration=True))
    return destination


def test_unmapped_pricing_selector_uses_explicit_ore_default_and_today_policy_fails(tmp_path, result):
    copy = _copied_ore(tmp_path)
    original = copy.read_text()
    assert requires_fixing_aware_swap_contract(copy)
    resolved = read_configured_eur_swap_request(copy)
    assert resolved.asof == date(2016, 2, 5)
    assert resolved.use_at_par_coupons_curves is True
    assert resolved.use_at_par_coupons_trades is True
    copy.write_text(original.replace('name="pricing">default', 'name="pricing">nonexistent'))
    fallback = read_configured_eur_swap_request(copy)
    assert fallback.pricing_role.requested_configuration == "nonexistent"
    assert fallback.pricing_role.selected_configuration == "default"
    assert price_configured_eur_swaps(copy).npvs == result.npvs
    copy.write_text(original.replace('name="implyTodaysFixings">N',
                                     'name="implyTodaysFixings">Y'))
    with pytest.raises(ValueError, match="implyTodaysFixings=N"):
        read_configured_eur_swap_request(copy)


def test_fixing_aware_route_rejects_unsupported_coupon_projection_override(tmp_path):
    copy = _copied_ore(tmp_path)
    original = copy.read_text()
    assert requires_fixing_aware_swap_contract(copy)
    copy.write_text(original.replace(
        "</Setup>",
        "<Parameter name=\"useAtParCouponsTrades\">N</Parameter></Setup>"))
    with pytest.raises(ValueError, match="requires at-par trade coupons"):
        read_configured_eur_swap_request(copy)


def test_fixing_aware_route_rejects_unsupported_curve_coupon_mode(tmp_path):
    copy = _copied_ore(tmp_path)
    original = copy.read_text()
    copy.write_text(original.replace(
        "</Setup>",
        "<Parameter name=\"useAtParCouponsCurves\">N</Parameter></Setup>"))
    with pytest.raises(ValueError, match="requires at-par curve coupons"):
        read_configured_eur_swap_request(copy)


def _calendar_cli_reports(ore_xml):
    completed = subprocess.run(
        [sys.executable, "-m", "ingot", str(ore_xml)], cwd=ore_xml.parent.parent,
        capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr + completed.stdout
    output = ore_xml.parent.parent / "Output"
    npv, flows = [(output / f"{name}.csv").read_text() for name in ("npv", "flows")]
    rows = csv.DictReader(line.removeprefix("#") for line in npv.splitlines())
    return {row["TradeId"]: float(row["NPV"]) for row in rows}, flows


def test_calendar_adjustment_matches_native_example51_custom_target_holiday(tmp_path, result):
    copy = _copied_ore(tmp_path)
    root = ET.parse(copy).getroot()
    ET.SubElement(root.find("./Setup"), "Parameter", {"name": "calendarAdjustment"}).text = "calendar.xml"
    copy.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    (copy.parent / "calendar.xml").write_text(
        "<CalendarAdjustments><Calendar name='TARGET'><AdditionalHolidays>"
        "<Date>2016-03-01</Date></AdditionalHolidays><AdditionalBusinessDays/>"
        "</Calendar></CalendarAdjustments>")
    request = read_configured_eur_swap_request(copy)
    assert request.calendar_adjustments == (("TARGET", ("2016-03-01",), ()),)
    with pytest.raises(ValueError, match="requires the isolated ordinary CLI"):
        price_configured_eur_swaps(copy)
    adjusted, flows = _calendar_cli_reports(copy)
    assert adjusted == pytest.approx({
        "Swap_Euribor": -378127.979981, "Swap_OIS": 282677.792314}, abs=1e-6)
    moved = next(row for row in csv.DictReader(
        line.removeprefix("#") for line in flows.splitlines())
        if row["TradeId"] == "Swap_Euribor" and row["LegNo"] == "0"
        and row["CashflowNo"] == "1")
    assert (moved["PayDate"], moved["AccrualStartDate"], moved["AccrualEndDate"]) == (
        "2016-03-02", "2015-03-02", "2016-03-02")
    assert float(moved["Amount"]) == pytest.approx(98510.0, abs=1e-8)
    assert adjusted["Swap_Euribor"] - dict(result.npvs)["Swap_Euribor"] == pytest.approx(
        -1384.141264, abs=1e-6)


def test_conflicting_calendar_inputs_a_b_a_are_isolated(tmp_path):
    copy = _copied_ore(tmp_path)
    root = ET.parse(copy).getroot()
    ET.SubElement(root.find("./Setup"), "Parameter", {"name": "calendarAdjustment"}).text = "calendar.xml"
    copy.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    calendar_file = copy.parent / "calendar.xml"
    holiday = ("<CalendarAdjustments><Calendar name='TARGET'><AdditionalHolidays>"
               "<Date>2016-03-01</Date></AdditionalHolidays><AdditionalBusinessDays/>"
               "</Calendar></CalendarAdjustments>")
    business_day = ("<CalendarAdjustments><Calendar name='TARGET'><AdditionalHolidays/>"
                    "<AdditionalBusinessDays><Date>2016-03-01</Date></AdditionalBusinessDays>"
                    "</Calendar></CalendarAdjustments>")
    target, day = ql.TARGET(), ql.Date(1, 3, 2016)
    original = (tuple(target.addedHolidays()), tuple(target.removedHolidays()))
    assert target.isBusinessDay(day)
    outcomes = []
    for definition in (holiday, business_day, holiday):
        calendar_file.write_text(definition)
        outcomes.append(_calendar_cli_reports(copy))
        assert target.isBusinessDay(day)
        assert original == (tuple(target.addedHolidays()), tuple(target.removedHolidays()))
    first_a, b, second_a = outcomes
    assert first_a == second_a
    assert b[0]["Swap_Euribor"] != first_a[0]["Swap_Euribor"]
    assert b[1] != first_a[1]


def test_unknown_setup_settings_fail_closed_instead_of_being_ignored(tmp_path):
    copy = _copied_ore(tmp_path)
    root = ET.parse(copy).getroot()
    ET.SubElement(root.find("./Setup"), "Parameter", {"name": "unmodeledEconomicSetting"}).text = "Y"
    copy.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    with pytest.raises(ValueError, match="unsupported ORE Setup parameter"):
        read_configured_eur_swap_request(copy)


def test_unknown_setup_settings_fail_closed_instead_of_being_ignored(tmp_path):
    copy = _copied_ore(tmp_path)
    root = ET.parse(copy).getroot()
    ET.SubElement(root.find("./Setup"), "Parameter", {"name": "unmodeledEconomicSetting"}).text = "Y"
    copy.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    with pytest.raises(ValueError, match="unsupported ORE Setup parameter"):
        read_configured_eur_swap_request(copy)


def test_alternate_raw_market_configuration_routes_by_selected_curve_ids(result, tmp_path):
    alternate = _alternate_config_ore(tmp_path)
    alt_result = price_configured_eur_swaps(alternate)
    assert alt_result.request.pricing_role.requested_configuration == "pricing_alt"
    assert alt_result.request.pricing_role.selected_configuration == "pricing_alt"
    assert alt_result.request.pricing_role.objects["DiscountingCurves"].values["EUR"] == \
        "Yield/EUR/ALT_DISC"
    assert alt_result.request.pricing_role.objects["IndexForwardingCurves"].values["EUR-EURIBOR-6M"] == \
        "Yield/EUR/ALT_FWD"
    closure = build_eur_swap_curve_closure(
        alt_result.request.market_sources, alt_result.request.asof,
        alt_result.request.pricing_role, required_indices=("EUR-EONIA", "EUR-EURIBOR-6M"))
    assert closure.discount.curve_id == "ALT_DISC"
    assert closure.euribor_6m.curve_id == "ALT_FWD"
    assert alt_result.npvs == result.npvs
    assert tuple(row.signed_npv for row in alt_result.coupons) == \
        tuple(row.signed_npv for row in result.coupons)
    assert render_ore_swap_reports(alt_result) == render_ore_swap_reports(result)

    market_path = alternate.parent / "todaysmarket.xml"
    market = ET.parse(market_path).getroot()
    forward = market.find("./IndexForwardingCurves[@id='forward_alt']/Index[@name='EUR-EURIBOR-6M']")
    forward.text = "Yield/EUR/ALT_DISC"
    market_path.write_bytes(ET.tostring(market, encoding="utf-8", xml_declaration=True))
    with pytest.raises(ValueError, match="selected EUR discount, EONIA, and Euribor roles differ"):
        price_configured_eur_swaps(alternate)


def test_digest_binds_all_raw_files_and_separate_curve_graph(result):
    assert len(result.source_digest) == len(result.graph_digest) == 64
    assert result.source_digest != result.graph_digest
    assert _source_digest(result.graph_digest, result.source_hashes) == result.source_digest
    assert {name for name, _ in result.source_hashes} == {
        "ore.xml", "portfolio", "fixings", "curveConfigFile", "conventionsFile",
        "marketDataFile", "marketConfigFile", "pricingEnginesFile"}
    for name, digest in result.source_hashes:
        changed = tuple((key, "0" * 64 if key == name else value)
                        for key, value in result.source_hashes)
        assert _source_digest(result.graph_digest, changed) != result.source_digest


def _result_bound_to_file(source: Path):
    source_hash = sha256(source.read_bytes()).hexdigest()
    request = SimpleNamespace(source_files=(("ore.xml", source),), counterparties=())
    return ConfiguredEurSwapPricingResult(
        request=request, coupons=(), npvs=(), source_digest="0" * 64,
        graph_digest="1" * 64, source_hashes=(("ore.xml", source_hash),),
    )


def test_pricing_result_revalidates_source_identity_before_publication(tmp_path):
    source = tmp_path / "ore.xml"
    source.write_text("<ORE/>\n")
    result = _result_bound_to_file(source)
    result.validate_sources_current()

    source.write_text("<ORE><Changed/></ORE>\n")
    with pytest.raises(ValueError, match="raw ORE swap inputs changed before report publication"):
        result.validate_sources_current()


def test_pricing_result_rejects_nonregular_rebound_source(tmp_path):
    source = tmp_path / "ore.xml"
    source.write_text("<ORE/>\n")
    result = _result_bound_to_file(source)
    link = tmp_path / "ore-link.xml"
    link.symlink_to(source)
    result = replace(
        result, request=SimpleNamespace(source_files=(("ore.xml", link),), counterparties=()),
    )
    with pytest.raises(ValueError, match="raw ORE swap source is not a regular file"):
        result.validate_sources_current()
