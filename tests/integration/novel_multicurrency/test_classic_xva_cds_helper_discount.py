"""Fresh native evidence for helper-only discount roles in CDS par conversion."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.risk_inputs.ore_xva_sensitivity import resolve_xva_sensitivity
from ingot.adapters.risk_inputs.ore_xva_sensitivity_market import build_xva_sensitivity_market
from ingot.adapters.risk_inputs.ore_xva_sensitivity_par import build_xva_par_jacobian_diagnostic
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import build_exposure_linear_calibrated_run
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml

from .cases import _execute, _raw_hashes, _set, original_sources
from .test_static_xva_market_roles import _classic_case, _set_classic_par_sensitivity, classic_xva_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")
_PAR = "xva_par_sensitivity_cva.csv"
_ZERO = "xva_zero_sensitivity_cva.csv"
_ALTERNATE = "cds-helper-discount-alternate"


def _holdout_credit_and_currency(case):
    """Use a GBP helper and a separate genuine, shared GBP hazard source."""
    shared = case.parent / "Input"
    config = shared / "curveconfig.xml"
    tree = ET.parse(config)
    defaults = tree.find("DefaultCurves")
    node = deepcopy(defaults.find("DefaultCurve[CurveId='CPTY_A_SR_USD']"))
    _set(node, "CurveId", "CPTY_A_SR_GBP")
    _set(node, "Currency", "GBP")
    selected_quotes = (*node.findall("./Quotes/Quote"), node.find("RecoveryRate"))
    changed_quotes = {quote.text: quote.text.replace("/USD", "/GBP") for quote in selected_quotes}
    for quote in selected_quotes:
        quote.text = changed_quotes[quote.text]
    defaults.append(node)
    tree.write(config)
    market_data = shared / "market_20160205_flat.txt"
    new_rows = []
    for line in market_data.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in changed_quotes:
            new_rows.append(f"{fields[0]} {changed_quotes[fields[1]]} {fields[2]}")
    assert len(new_rows) == len(changed_quotes)
    with market_data.open("a") as stream:
        stream.write("\n" + "\n".join(new_rows) + "\n")
    today = shared / "todaysmarket.xml"
    market = ET.parse(today)
    _set(market, "./DefaultCurves[@id='default']/DefaultCurve[@name='CPTY_A']",
         "Default/GBP/CPTY_A_SR_GBP")
    market.write(today)
    simulation = case / "Input/xvasensimarket.xml"
    market = ET.parse(simulation)
    ET.SubElement(market.find("./Market/Currencies"), "Currency").text = "GBP"
    market.write(simulation)
    sensitivity = case / "Input/sensitivity.xml"
    tree = ET.parse(sensitivity)
    _set(tree, "./CreditCurves/CreditCurve/Currency", "GBP")
    tree.write(sensitivity)


def _stage_helper_case(source, path, *, arm="shared", par=True, sensitivity=True):
    case = _classic_case(source, path, ordinary=arm != "holdout", sensitivity=sensitivity, split=False)
    _set_classic_par_sensitivity(case, enabled=par)
    today = case.parent / "Input/todaysmarket.xml"
    tree = ET.parse(today)
    role = deepcopy(tree.find("./Configuration[@id='xois_eur']"))
    role.set("id", _ALTERNATE)
    _set(role, "DiscountingCurvesId", _ALTERNATE)
    section = deepcopy(tree.find("./DiscountingCurves[@id='xois_eur']"))
    section.set("id", _ALTERNATE)
    _set(section, "DiscountingCurve[@currency='USD']", "Yield/USD/USD1D")
    _set(section, "DiscountingCurve[@currency='GBP']", "Yield/GBP/GBP1D")
    tree.getroot().extend((role, section))
    tree.write(today)
    if arm in {"pricing", "simulation", "holdout"}:
        entry = case / "Input/ore.xml"
        ore = ET.parse(entry)
        role_name = "pricing" if arm == "holdout" else arm
        _set(ore, f"./Markets/Parameter[@name='{role_name}']", _ALTERNATE)
        ore.write(entry)
    if arm == "holdout":
        _holdout_credit_and_currency(case)
    return case


def _rows(case, name):
    output = case / "Output" / name
    with output.open() as stream:
        return list(csv.DictReader(stream))


def _keyed(case, name):
    rows = _rows(case, name)
    keys = ("#NettingSetId", "TradeId", "Factor_1", "Factor_2")
    keyed = {tuple(row[key] for key in keys): row for row in rows}
    assert len(keyed) == len(rows)
    return keyed


def _manifest(case):
    return json.loads((case / "Output/ingot_original_report_manifest.json").read_text())


def _role_arm(source, root, arm):
    candidate = _stage_helper_case(source, root / "ingot", arm=arm)
    shutil.copytree(root / "ingot", root / "native")
    native = root / "native/Examples/Case"
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    a, b = _execute(native, native=True), _execute(candidate)
    assert a.returncode == b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    assert _manifest(candidate)["complete"]
    native_par, candidate_par = _keyed(native, _PAR), _keyed(candidate, _PAR)
    assert native_par.keys() == candidate_par.keys() and len(native_par) == 6
    for key, row in native_par.items():
        assert row["IsPar"] == "true" and float(row["Delta"]) != 0
        got = candidate_par[key]
        assert row.keys() == got.keys()
        for label, value in row.items():
            if label == "Base XVA":
                assert float(got[label]) == pytest.approx(float(value), rel=0., abs=0.00011)
            else:
                assert got[label] == value, (key, label)
    native_zero = _keyed(native, _ZERO)
    assert _keyed(candidate, _ZERO) == native_zero
    assert _keyed(candidate, "xva_par_sensitivity_dva.csv") == _keyed(native, "xva_par_sensitivity_dva.csv")

    native_quotes = {row["#ParKey"]: float(row["BaseParRate"])
                     for row in _rows(native, "scenario_par_rates.csv")}
    return hashes, native_par, native_zero, native_quotes, candidate


def _assert_diagnostic_quotes(candidate, native_quotes):
    run = build_exposure_linear_calibrated_run(candidate / "Input/ore.xml")
    assembly = run.assembly
    sensitivity = resolve_xva_sensitivity(
        parse_sensitivity_xml(assembly.source_files["xvaSensitivityConfigFile"]),
        assembly, base_currency=assembly.report_request.base_currency,
    )
    state = build_xva_sensitivity_market(assembly, sensitivity)
    assert not state.market.curve_grids and not state.market.index_curve_grids
    result = build_xva_par_jacobian_diagnostic(
        assembly, sensitivity, state, fine_dates=run.calibrated_run.generated_paths.scenarios.grid.calendar_dates,
        base_currency=assembly.report_request.base_currency,
    )
    assert len(result.keys) == len(native_quotes) == 2
    assert all(key.kind == "SURVIVAL_PROBABILITY" for key in result.keys)
    assert result.base_quotes == pytest.approx(tuple(native_quotes[k] for k in sorted(native_quotes)),
                                               rel=0., abs=6e-12)


def test_native_classic_cds_helper_discount_roles_with_gbp_holdout(classic_xva_sources, tmp_path):
    arms = ("shared", "pricing", "simulation", "holdout")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(_role_arm, classic_xva_sources, tmp_path / name, name) for name in arms}
        results = {name: job.result() for name, job in jobs.items()}
    # Diagnostic API uses process-wide QuantLib state; only child CLI runs
    # are parallel. The in-process source quotes are evaluated serially.
    for _, _, _, native_quotes, candidate in results.values():
        _assert_diagnostic_quotes(candidate, native_quotes)
    base_inputs, base_par, base_zero, base_quote, _ = results["shared"]
    for arm in ("pricing", "simulation"):
        hashes = results[arm][0]
        assert hashes.keys() == base_inputs.keys()
        assert {key for key in hashes if hashes[key] != base_inputs[key]} == {"Examples/Case/Input/ore.xml"}
    assert results["pricing"][3] != base_quote
    assert results["pricing"][1] != base_par
    assert results["pricing"][2] == base_zero
    assert results["simulation"][3] == base_quote
    assert results["simulation"][2] != base_zero
    assert results["holdout"][3] not in (base_quote, results["pricing"][3])
    assert results["holdout"][2] == base_zero


@pytest.mark.parametrize("control,reason", (
    ("missing-currency", "helper discount currency USD is missing or duplicated in the sensitivity market"),
    ("explicit-index", "explicit index discount for a classic XVA CDS helper is unsupported"),
    ("non-spreaded", "helper-only discount requires configured spreaded term structures"),
))
def test_cds_helper_without_verified_source_does_not_publish_a_par_report(
    classic_xva_sources, tmp_path, control, reason,
):
    case = _stage_helper_case(classic_xva_sources, tmp_path)
    if control == "missing-currency":
        path = case / "Input/xvasensimarket.xml"
        tree = ET.parse(path)
        currencies = tree.find("./Market/Currencies")
        currencies.remove(currencies.find("Currency[.='USD']"))
    else:
        path = case / "Input/sensitivity.xml"
        tree = ET.parse(path)
        if control == "explicit-index":
            ET.SubElement(tree.find("./CreditCurves/CreditCurve/ParConversion"), "DiscountCurve").text = "USD-LIBOR-3M"
        else:
            _set(tree, "UseSpreadedTermStructures", "false")
    tree.write(path)
    before = _raw_hashes(case)
    result = _execute(case)
    assert result.returncode == 255
    assert reason in result.stdout + result.stderr
    assert not _manifest(case)["core_analytics_complete"]
    assert not (case / "Output" / _PAR).exists()
    assert before == _raw_hashes(case)


@pytest.mark.parametrize("sensitivity", (True, False), ids=("zero-only", "ordinary-only"))
def test_cds_helper_par_resolution_does_not_change_other_requests(classic_xva_sources, tmp_path, sensitivity):
    candidate = _stage_helper_case(classic_xva_sources, tmp_path / "ingot", par=False, sensitivity=sensitivity)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    assert _execute(native, native=True).returncode == 0
    result = _execute(candidate)
    assert result.returncode == 0, result.stdout + result.stderr
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    for case in (native, candidate):
        assert not (case / "Output" / _PAR).exists()
    assert _manifest(candidate)["complete"]
    if sensitivity:
        assert _keyed(candidate, _ZERO) == _keyed(native, _ZERO)
    else:
        assert not (candidate / "Output" / _ZERO).exists()
        assert (native / "Output/xva.csv").read_bytes() == (candidate / "Output/xva.csv").read_bytes()


@pytest.mark.parametrize("kind,scheme", (("Relative", "Forward"), ("Absolute", "Backward"),
                                          ("Absolute", "Central")))
def test_unproven_helper_only_par_shifts_fail_closed_but_zero_runs(
        classic_xva_sources, tmp_path, kind, scheme):
    candidate = _stage_helper_case(classic_xva_sources, tmp_path / "ingot")
    sensitivity = candidate / "Input/sensitivity.xml"
    tree = ET.parse(sensitivity)
    definition = tree.find("./CreditCurves/CreditCurve")
    _set(definition, "ShiftType", kind)
    _set(definition, "ShiftScheme", scheme)
    if kind == "Relative":
        _set(definition, "ShiftSize", "0.01")
    tree.write(sensitivity)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    shutil.copytree(tmp_path / "ingot", tmp_path / "zero-only")
    native = tmp_path / "native/Examples/Case"
    zero_only = tmp_path / "zero-only/Examples/Case"
    _set_classic_par_sensitivity(zero_only, enabled=False)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    result = _execute(native, native=True)
    native_zero = _keyed(native, _ZERO)
    assert len(native_zero) == 6
    if scheme == "Backward":
        assert not (native / "Output" / _PAR).exists()
        assert "Failed to run analytics XVA_SENSITIVITY" in result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        native_par = _keyed(native, _PAR)
        assert len(native_par) == 6
        assert {row["ShiftSize_1"] for row in native_par.values()} == {"0.000100"}
        if kind == "Relative":
            net_deltas = {row["Delta"] for row in native_par.values() if not row["TradeId"]}
            assert net_deltas == {"-23.2881", "429.7191"}

    result = _execute(candidate)
    assert result.returncode == 255
    reason = f"requires absolute forward shifts; got {kind.lower()} {scheme.lower()}"
    assert reason in result.stdout + result.stderr
    assert not _manifest(candidate)["core_analytics_complete"]
    assert not (candidate / "Output" / _PAR).exists()
    assert hashes == _raw_hashes(candidate) == _raw_hashes(native)

    result = _execute(zero_only)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _manifest(zero_only)["complete"]
    assert not (zero_only / "Output" / _PAR).exists()
    candidate_zero = _keyed(zero_only, _ZERO)
    assert candidate_zero.keys() == native_zero.keys()
    for key, row in native_zero.items():
        # Native's pre-existing Central gamma column can be populated even
        # with ComputeGamma=N. Only the helper-only par boundary changes.
        columns = row.keys() - {"Gamma"} if scheme == "Central" else row.keys()
        assert {field: candidate_zero[key][field] for field in columns} == {
            field: row[field] for field in columns}


@pytest.mark.parametrize("invalid_helper", (False, True))
def test_jacobi_without_enabled_par_ignores_cds_helper_controls_like_native(
        classic_xva_sources, tmp_path, invalid_helper):
    candidate = _stage_helper_case(classic_xva_sources, tmp_path / "ingot", par=False)
    entry = candidate / "Input/ore.xml"
    tree = ET.parse(entry)
    _set(tree, "./Analytics/Analytic[@type='xvaSensitivity']/Parameter[@name='outputJacobi']", "Y")
    tree.write(entry)
    if invalid_helper:
        sensitivity = candidate / "Input/sensitivity.xml"
        definition = ET.parse(sensitivity)
        par = definition.find("./CreditCurves/CreditCurve/ParConversion")
        ET.SubElement(par, "DiscountCurve").text = "UNCONFIGURED-INDEX"
        definition.write(sensitivity)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    a, b = _execute(native, native=True), _execute(candidate)
    assert a.returncode == b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    assert _manifest(candidate)["complete"]
    for case in (native, candidate):
        assert not list((case / "Output").glob("xva_par_sensitivity_*.csv"))
        assert not list((case / "Output").glob("*jacobi*.csv"))
    assert not any("jacobian" in item["name"] for item in _manifest(candidate)["artifacts"])
    assert _keyed(candidate, _ZERO) == _keyed(native, _ZERO)
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
