"""Fresh pinned ORE proof for named funding on the generic linear XML route."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
import json
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.exposure_linear_xva_controls import FUNDING_FIELDS

from .cases import _execute, _funding, _raw_hashes, _rows, _set, _stage, _treasury, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")

_ROLES = {"pricing": "ois", "simulation": "funding-simulation-yields",
          "fallback": "xois_eur", "decoy": "default"}
_ALIASES = {"borrow": "BANK_EUR_BORROW", "lend": "BANK_EUR_LEND"}
_FIELDS = ("CVA", "DVA", *FUNDING_FIELDS)
_INVARIANTS = ("npv.csv", "flows.csv", "rawcube.csv", "netcube.csv", "cube.csv.gz", "scenariodata.csv.gz")


def _stage_funding(source, destination, *, active=False, bump=None, omit_simulation_lend=False,
                   invalid_alias=None, ccs=None, index_lend_alias=None):
    kind, trades = "fra", _treasury(source)
    if ccs == "only":
        kind, trades = "ccs", _funding(source)
    elif ccs == "mixed":
        trades = (*_funding(source), trades[-2])
    case = _stage(source, destination, kind, trades,
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=829)
    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    _set(ore, "Markets/Parameter[@name='pricing']", "collateral_inccy")
    _set(ore, "Markets/Parameter[@name='simulation']", "funding-simulation")
    xva = ore.find("./Analytics/Analytic[@type='xva']")
    for key, value in (("dva", "Y"), ("dvaName", "BANK"), ("fva", "Y"),
                       ("fvaBorrowingCurve", _ALIASES["borrow"]),
                       ("fvaLendingCurve", index_lend_alias or _ALIASES["lend"])):
        node = xva.find(f"Parameter[@name='{key}']")
        if node is None:
            node = ET.SubElement(xva, "Parameter", name=key)
        node.text = value
    ore.write(entry)
    sim_path = case / "Input" / ore.findtext(
        "./Analytics/Analytic[@type='simulation']/Parameter[@name='simulationConfigFile']")
    simulation = ET.parse(sim_path)
    _set(simulation, "Parameters/Samples", 16)
    simulation.write(sim_path)
    if active:
        netting_path = case / "Input/netting.xml"
        netting = ET.parse(netting_path)
        for net in netting.findall("NettingSet"):
            _set(net, "ActiveCSAFlag", "true")
            details = net.find("CSADetails")
            for key, value in (("ThresholdPay", 45000), ("ThresholdReceive", 55000),
                               ("MinimumTransferAmountPay", 5000), ("MinimumTransferAmountReceive", 3500),
                               ("MarginPeriodOfRisk", "2W")):
                _set(details, key, value)
        netting.write(netting_path)

    shared = case.parent / "Input"
    today_path = shared / "todaysmarket.xml"
    today = ET.parse(today_path)
    root = today.getroot()
    config = deepcopy(root.find("./Configuration[@id='collateral_inccy']"))
    config.set("id", "funding-simulation")
    _set(config, "YieldCurvesId", _ROLES["simulation"])
    root.insert(1, config)
    simulation_yields = deepcopy(root.find("./YieldCurves[@id='ois']"))
    simulation_yields.set("id", _ROLES["simulation"])
    root.append(simulation_yields)
    assert root.findtext("./Configuration[@id='default']/YieldCurvesId") == _ROLES["fallback"]

    curve_path = shared / "curveconfig.xml"
    curves = ET.parse(curve_path)
    yields = curves.find("YieldCurves")
    quotes = []
    for role, section_id in _ROLES.items():
        section = root.find(f"./YieldCurves[@id='{section_id}']")
        for direction, alias in _ALIASES.items():
            named = section.find(f"./YieldCurve[@name='{alias}']")
            if direction == "lend" and role == "simulation" and omit_simulation_lend:
                section.remove(named)
                continue
            if direction == "lend" and role == "fallback" and invalid_alias == "missing":
                section.remove(named)
                continue
            source_id = f"FUND_{role.upper()}_{direction.upper()}"
            ccy = "USD" if direction == "lend" and role == "fallback" and invalid_alias == "currency" else "EUR"
            named.text = f"Yield/{ccy}/{source_id}"
            if index_lend_alias and direction == "lend" and role != "decoy":
                named.set("name", index_lend_alias)
            curve = deepcopy(yields.find(f"./YieldCurve[CurveId='{alias}']"))
            _set(curve, "CurveId", source_id)
            for quote in curve.findall("Segments/ZeroSpread/Quotes/Quote"):
                quote.text = quote.text.replace(alias, source_id)
                spread = -.001 if direction == "borrow" else .005
                if (role, direction) == bump:
                    spread += .002
                quotes.append(f"20160205 {quote.text} {spread:.6f}\n")
            yields.append(curve)
    today.write(today_path)
    curves.write(curve_path)
    market_data = shared / ore.findtext("./Setup/Parameter[@name='marketDataFile']").rsplit("/", 1)[-1]
    with market_data.open("a") as stream:
        stream.write("\n" + "".join(quotes))
    return case


def _manifest(case):
    return json.loads((case / "Output/ingot_original_report_manifest.json").read_text())


def _report(case, name):
    raw = (case / "Output" / name).read_bytes()
    return gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw


def _xva(case):
    return _rows(case, "xva.csv", ("#TradeId", "NettingSetId"))


def _pair(source, path, *, active, bump, missing):
    candidate = _stage_funding(source, path / "ingot", active=active, bump=bump,
                              omit_simulation_lend=missing)
    shutil.copytree(path / "ingot", path / "native")
    native = path / "native/Examples/Case"
    hashes = _raw_hashes(candidate)
    assert hashes == _raw_hashes(native)
    expected, actual = _execute(native, native=True), _execute(candidate)
    assert expected.returncode == actual.returncode == 0, (
        expected.stdout + expected.stderr + actual.stdout + actual.stderr)
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    manifest = _manifest(candidate)
    assert manifest["complete"] and manifest["capability"] == "exposure_linear_lgm_original"
    scope = next(item for item in manifest["artifacts"] if item["name"] == "simulation_scope")
    assert set(scope["computed_adjustments"]) == set(_FIELDS)
    assert bool(scope.get("active_csa_diagnostic_netting_sets")) == active
    a, b = _xva(native), _xva(candidate)
    assert a.keys() == b.keys() and len(a) == 8
    assert {key: tuple(row[f] for f in _FIELDS) for key, row in a.items()} == {
        key: tuple(row[f] for f in _FIELDS) for key, row in b.items()}
    assert _report(native, "npv.csv") == _report(candidate, "npv.csv")
    return (native, candidate), hashes


def _funding_only_changes(expected_case, actual_case, changed_direction):
    for report in _INVARIANTS:
        assert _report(expected_case, report) == _report(actual_case, report), report
    expected, actual = _xva(expected_case), _xva(actual_case)
    assert expected.keys() == actual.keys()
    prefix = {"borrow": "FCA", "lend": "FBA"}.get(changed_direction)
    for field in _FIELDS:
        baseline = [float(row[field]) for row in expected.values()]
        current = [float(actual[key][field]) for key in expected]
        if prefix is not None and field.startswith(prefix):
            assert sum(current) > sum(baseline), field
        else:
            assert current == baseline, field


@pytest.mark.parametrize("active", (False, True), ids=("inactive", "active-symmetric"))
def test_native_funding_simulation_overlay_and_input_invariance(original_sources, tmp_path, active):
    arms = {"base": (None, False), "missing-base": (None, True),
            "missing-fallback-lend": (("fallback", "lend"), True),
            "missing-decoy-lend": (("decoy", "lend"), True)}
    roles = ("pricing", "simulation") if active else tuple(_ROLES)
    arms.update({f"{role}-{side}": ((role, side), False) for role in roles for side in _ALIASES})

    def run(name, settings):
        bump, missing = settings
        return name, _pair(original_sources, tmp_path / name, active=active, bump=bump, missing=missing)

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run, name, settings) for name, settings in arms.items()]
        results = dict(job.result() for job in jobs)
    for name, (bump, missing) in arms.items():
        comparator = "missing-base" if missing and name != "missing-base" else "base"
        sides, hashes = results[name]
        reference, reference_hashes = results[comparator]
        change = bump[1] if bump and (bump[0] == "simulation" or (missing and bump[0] == "fallback")) else None
        for before, after in zip(reference, sides, strict=True):
            _funding_only_changes(before, after, change)
        assert hashes.keys() == reference_hashes.keys()
        changed_inputs = {key for key in hashes if hashes[key] != reference_hashes[key]}
        assert changed_inputs == (
            {"Examples/Input/market_20160205.txt"} if bump else
            {"Examples/Input/todaysmarket.xml", "Examples/Input/curveconfig.xml", "Examples/Input/market_20160205.txt"}
            if name == "missing-base" else set())
    for i in (0, 1):
        assert _xva(results["missing-fallback-lend"][0][i]) == _xva(results["simulation-lend"][0][i])


@pytest.mark.parametrize("invalid_alias", ("missing", "currency"))
def test_unavailable_simulation_funding_cannot_publish_complete_xva(original_sources, tmp_path, invalid_alias):
    case = _stage_funding(original_sources, tmp_path, omit_simulation_lend=True, invalid_alias=invalid_alias)
    hashes = _raw_hashes(case)
    result = _execute(case)
    assert result.returncode == 255
    assert "selected funding curve 'BANK_EUR_LEND' has wrong or unavailable currency/role" in result.stdout + result.stderr
    assert not _manifest(case)["core_analytics_complete"]
    assert not (case / "Output/xva.csv").exists()
    assert _raw_hashes(case) == hashes


@pytest.mark.parametrize("ccs", ("only", "mixed"))
def test_ccs_with_split_funding_is_still_unsupported(original_sources, tmp_path, ccs):
    case = _stage_funding(original_sources, tmp_path, ccs=ccs, bump=("simulation", "borrow"))
    hashes = _raw_hashes(case)
    result = _execute(case)
    assert result.returncode == 255
    manifest = _manifest(case)
    reasons = [manifest.get("error") or "", *(reason for entry in manifest["artifacts"]
                                              for reason in entry.get("blockers", ()))]
    assert any("split pricing/simulation funding bindings are unsupported" in reason for reason in reasons)
    assert not manifest["core_analytics_complete"]
    assert not (case / "Output/xva.csv").exists()
    assert _raw_hashes(case) == hashes


@pytest.mark.parametrize("alias,native_lending", (("EUR-EONIA", "0.00"), ("EUR-EURIBOR365-3M", "#N/A")))
def test_index_aliases_are_not_genuine_named_funding_curves(original_sources, tmp_path, alias, native_lending):
    candidate = _stage_funding(original_sources, tmp_path / "ingot", index_lend_alias=alias)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    hashes = _raw_hashes(candidate)
    assert hashes == _raw_hashes(native)
    expected, actual = _execute(native, native=True), _execute(candidate)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    # Native ignores both named YieldCurves recipes. EUR-EONIA resolves to
    # the OIS benchmark, while EUR-EURIBOR365-3M has no forwarding mapping.
    rows = _xva(native)
    assert len(rows) == 8
    assert all(row["FBA"] == native_lending for (trade, _), row in rows.items() if not trade)
    assert actual.returncode == 255
    manifest = _manifest(candidate)
    assert f"funding alias {alias!r} overlaps ORE's index namespace" in manifest["error"]
    assert not manifest["core_analytics_complete"]
    assert not (candidate / "Output/xva.csv").exists()
    assert hashes == _raw_hashes(candidate) == _raw_hashes(native)
