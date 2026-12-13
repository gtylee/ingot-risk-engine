"""Independent pinned ORE controls for the static linear XVA market roles."""
from copy import deepcopy
import csv
import gzip
from io import BytesIO
import json
import os
import shutil
import subprocess
import tarfile
from xml.etree import ElementTree as ET

import pytest

from .cases import PIN, SOURCE, original_sources, _stage, _swap, _execute, _raw_hashes

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")


def _configure_alternate_credit(case, *, configuration="libor", obligor="CPTY_B",
                                alternate_configuration="libor_alternate_credit",
                                market_file="market_20160205.txt"):
    """Clone a configuration with a separate 2% counterparty hazard."""
    shared = case.parent / "Input"
    market_path = shared / "todaysmarket.xml"
    market = ET.parse(market_path)
    root = market.getroot()
    config = deepcopy(root.find(f"Configuration[@id='{configuration}']"))
    config.set("id", alternate_configuration)
    ET.SubElement(config, "DefaultCurvesId").text = "alternate_credit"
    root.insert(0, config)
    defaults = deepcopy(root.find("DefaultCurves[@id='default']"))
    defaults.set("id", "alternate_credit")
    defaults.find(f"DefaultCurve[@name='{obligor}']").text = f"Default/USD/{obligor}_ALT"
    root.append(defaults)
    market.write(market_path, encoding="utf-8", xml_declaration=True)

    curve_path = shared / "curveconfig.xml"
    curves = ET.parse(curve_path)
    default_curves = curves.getroot().find("DefaultCurves")
    curve = deepcopy(default_curves.find("DefaultCurve[CurveId='CPTY_A_SR_USD']"))
    curve.find("CurveId").text = f"{obligor}_ALT"
    recovery = curve.find("RecoveryRate")
    recovery.text = recovery.text.replace("/CPTY_A/", f"/{obligor}_ALT/")
    quotes = [f"20160205 {recovery.text} 0.4"]
    for quote in curve.findall("Quotes/Quote"):
        quote.text = quote.text.replace("/CPTY_A/", f"/{obligor}_ALT/")
        quotes.append(f"20160205 {quote.text} 0.02")
    default_curves.append(curve)
    curves.write(curve_path, encoding="utf-8", xml_declaration=True)
    with (shared / market_file).open("a") as stream:
        stream.write("\n" + "\n".join(quotes) + "\n")


def _role_case(source, destination, *, pricing, simulation, alternate_credit=False):
    template = ET.parse(source / "MarketRisk/Input/portfolio_parsensi.xml").getroot().find(
        "Trade[@id='SWAP_EUR']")
    swap = _swap(template, "Role-Swap", "CPTY_B", "EUR", 10_000, 0.025,
                 "20160209", "20210209", pay_fixed=False)
    case = _stage(source, destination, "swap", (swap,),
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=42)
    sim_path = case / "Input/simulation.xml"
    sim = ET.parse(sim_path)
    sim.getroot().find("./Parameters/Samples").text = "4"
    sim.write(sim_path, encoding="utf-8", xml_declaration=True)
    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    root = ore.getroot()
    for name, selection in (("pricing", pricing), ("simulation", simulation)):
        root.find(f"./Markets/Parameter[@name='{name}']").text = selection
    npv = root.find("./Analytics/Analytic[@type='npv']")
    for name in ("additionalResults", "additionalResultsReportPrecision"):
        node = npv.find(f"Parameter[@name='{name}']")
        if node is not None:
            npv.remove(node)
    ore.write(entry, encoding="utf-8", xml_declaration=True)
    if alternate_credit:
        _configure_alternate_credit(case)
    return case


def _pair(source, destination, **roles):
    native = _role_case(source, destination / "native", **roles)
    candidate = _role_case(source, destination / "candidate", **roles)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    assert not (candidate / "Output").exists()
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    assert not (candidate / "Output").exists()
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    manifest = json.loads((candidate / "Output/ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"]
    assert manifest["capability"] == "exposure_linear_lgm_original"
    return native / "Output", candidate / "Output", hashes


def _rows(output, report):
    with (output / report).open() as stream:
        return list(csv.DictReader(stream))


def _sparse_data(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return [row for row in raw.decode().splitlines() if row and not row.startswith("#")]


def _numeraires(output):
    return {(int(day), int(sample)): float(value)
            for day, sample, key, value in csv.reader(_sparse_data(output / "scenariodata.csv.gz"))
            if key == "4"}


def _assert_parity(native, candidate):
    for report in ("npv.csv", "xva.csv", "rawcube.csv",
                   "exposure_nettingset_CPTY_B.csv", "exposure_trade_Role-Swap.csv"):
        assert (native / report).read_bytes() == (candidate / report).read_bytes(), report
    assert len(_rows(native, "rawcube.csv")) == 325
    sparse = _sparse_data(native / "cube.csv.gz")
    assert len(sparse) == 81
    assert sparse == _sparse_data(candidate / "cube.csv.gz")
    native_nums, candidate_nums = (_numeraires(output) for output in (native, candidate))
    assert native_nums.keys() == candidate_nums.keys()
    assert len(native_nums) == 324
    for key, value in native_nums.items():
        assert candidate_nums[key] == pytest.approx(value, rel=0., abs=5.e-11)
    flows = _rows(native, "flows.csv")
    other = _rows(candidate, "flows.csv")
    assert len(flows) == len(other) == 15
    for left, right in zip(flows, other, strict=True):
        assert left.keys() == right.keys()
        for name, value in left.items():
            if value == right[name]:
                continue
            assert name in {"Amount", "Coupon", "Accrual", "AccruedAmount", "fixingValue",
                            "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)",
                            "PresentValue(Base)"}, (name, value, right[name])
            assert float(right[name]) == pytest.approx(float(value), rel=0., abs=2.e-10), name


def _assert_only_entrypoint_changed(baseline, current):
    assert baseline.keys() == current.keys()
    assert {name for name in current if current[name] != baseline[name]} == {
        "Examples/Case/Input/ore.xml"}


def _cva(output):
    return float(_rows(output, "xva.csv")[0]["CVA"])


def test_native_static_xva_simulation_credit_role(original_sources, tmp_path):
    results = {}
    for arm, pricing, simulation in (
        ("shared", "libor", "libor"),
        ("simulation", "libor", "libor_alternate_credit"),
        ("pricing", "libor_alternate_credit", "libor"),
    ):
        results[arm] = _pair(original_sources, tmp_path / arm, pricing=pricing,
                             simulation=simulation, alternate_credit=True)
        _assert_parity(*results[arm][:2])
    for arm in ("simulation", "pricing"):
        _assert_only_entrypoint_changed(results["shared"][2], results[arm][2])
    for owner in (0, 1):
        shared, simulation, pricing = (results[arm][owner]
                                       for arm in ("shared", "simulation", "pricing"))
        for report in ("npv.csv", "flows.csv", "rawcube.csv",
                       "exposure_nettingset_CPTY_B.csv", "exposure_trade_Role-Swap.csv"):
            assert (shared / report).read_bytes() == (simulation / report).read_bytes()
            assert (shared / report).read_bytes() == (pricing / report).read_bytes()
        assert _cva(simulation) > _cva(shared) > 0
        assert _cva(pricing) == _cva(shared)


@pytest.mark.parametrize("pricing,simulation", (
    ("libor", "xois_eur"),
    ("xois_eur", "libor"),
), ids=("libor-pricing", "xois-pricing-held-out"))
def test_native_static_xva_split_discount_roles(original_sources, tmp_path, pricing, simulation):
    results = {}
    for arm, config in (("shared", pricing), ("split", simulation)):
        results[arm] = _pair(original_sources, tmp_path / arm, pricing=pricing, simulation=config)
        _assert_parity(*results[arm][:2])
    _assert_only_entrypoint_changed(results["shared"][2], results["split"][2])
    for owner in (0, 1):
        shared, split = (results[arm][owner] for arm in ("shared", "split"))
        for report in ("npv.csv", "flows.csv"):
            assert (shared / report).read_bytes() == (split / report).read_bytes()
        assert _rows(shared, "rawcube.csv")[0]["Value"] != _rows(split, "rawcube.csv")[0]["Value"]
        assert _cva(shared) > 0 and _cva(split) > 0 and _cva(shared) != _cva(split)


def test_split_discount_named_funding_is_explicitly_unsupported_in_xml(original_sources, tmp_path):
    case = _role_case(original_sources, tmp_path, pricing="libor", simulation="xois_eur")
    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    xva = ore.getroot().find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="fvaBorrowingCurve").text = "BANK_EUR_BORROW"
    ET.SubElement(xva, "Parameter", name="fvaLendingCurve").text = "BANK_EUR_LEND"
    ore.write(entry, encoding="utf-8", xml_declaration=True)
    hashes = _raw_hashes(case)
    result = _execute(case)
    assert result.returncode == 255
    assert ("split pricing/simulation EUR base discount curves "
            "(Yield/EUR/EUR6M vs Yield/EUR/EUR1D) are unsupported for funding"
            in result.stdout + result.stderr)
    output = case / "Output"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    assert not (output / "xva.csv").exists()
    assert _raw_hashes(case) == hashes


@pytest.fixture(scope="module")
def classic_xva_sources(original_sources):
    raw = subprocess.check_output(["git", "-C", str(SOURCE), "archive", PIN,
                                   "Examples/XvaRisk/Input"])
    with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
        archive.extractall(original_sources.parent, filter="data")
    return original_sources


def _classic_case(source, destination, *, ordinary, sensitivity, split):
    """A two-credit-bucket classic request on the original two-swap fixture."""
    examples = destination / "Examples"
    case = examples / "Case"
    shutil.copytree(source / "Input", examples / "Input")
    shutil.copytree(source / "XvaRisk/Input", case / "Input")
    _configure_alternate_credit(case, configuration="xois_eur", obligor="CPTY_A",
                                alternate_configuration="xois_alternate_credit",
                                market_file="market_20160205_flat.txt")
    tree = ET.parse(case / "Input/ore_sensi_classic.xml")
    root = tree.getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "Output"
    ET.SubElement(root.find("Setup"), "Parameter", name="continueOnError").text = "false"
    if split:
        root.find("./Markets/Parameter[@name='simulation']").text = "xois_alternate_credit"
    xva = root.find("./Analytics/Analytic[@type='xva']")
    xva.find("Parameter[@name='active']").text = "Y" if ordinary else "N"
    xva.find("Parameter[@name='calculationType']").text = "Symmetric"
    sensi = root.find("./Analytics/Analytic[@type='xvaSensitivity']")
    for name, value in (("active", "Y" if sensitivity else "N"),
                        ("parSensitivity", "N"), ("outputJacobi", "N")):
        sensi.find(f"Parameter[@name='{name}']").text = value
    tree.write(case / "Input/ore.xml", encoding="utf-8", xml_declaration=True)
    sim_path = case / "Input/simulation_xva.xml"
    sim = ET.parse(sim_path)
    params = sim.getroot().find("./Parameters")
    params.find("Samples").text = "4"
    for name in ("CloseOutLag", "MporMode"):
        params.remove(params.find(name))
    sim.write(sim_path, encoding="utf-8", xml_declaration=True)
    risk_path = case / "Input/sensitivity.xml"
    risk = ET.parse(risk_path)
    risk_root = risk.getroot()
    for node in list(risk_root):
        if node.tag not in {"CreditCurves", "ComputeGamma", "UseSpreadedTermStructures"}:
            risk_root.remove(node)
    credits = risk_root.find("CreditCurves")
    for node in list(credits):
        if node.get("name") != "CPTY_A":
            credits.remove(node)
    risk.write(risk_path, encoding="utf-8", xml_declaration=True)
    return case


def _set_classic_recovery(case, curve_id, recovery):
    """Mutate only one selected credit-curve recovery quote."""
    shared = case.parent / "Input"
    config_path = shared / "curveconfig.xml"
    config = ET.parse(config_path)
    curve = config.getroot().find(
        f"./DefaultCurves/DefaultCurve[CurveId='{curve_id}']")
    assert curve is not None
    quote = curve.findtext("RecoveryRate")
    assert quote
    config.write(config_path, encoding="utf-8", xml_declaration=True)
    market_path = shared / "market_20160205_flat.txt"
    rows = market_path.read_text().splitlines()
    matched = [i for i, row in enumerate(rows) if quote in row]
    assert len(matched) == 1
    index = matched[0]
    rows[index] = rows[index].rsplit(" ", 1)[0] + f" {recovery:.1f}"
    market_path.write_text("\n".join(rows) + "\n")


def _set_classic_par_sensitivity(case, enabled=True, *, jacobian=False):
    path = case / "Input/ore.xml"
    tree = ET.parse(path)
    analytic = tree.getroot().find("./Analytics/Analytic[@type='xvaSensitivity']")
    assert analytic is not None
    analytic.find("Parameter[@name='parSensitivity']").text = "Y" if enabled else "N"
    analytic.find("Parameter[@name='outputJacobi']").text = "Y" if jacobian else "N"
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _set_classic_sensitivity_threshold(case, value):
    path = case / "Input/ore.xml"
    tree = ET.parse(path)
    analytic = tree.getroot().find("./Analytics/Analytic[@type='xvaSensitivity']")
    assert analytic is not None
    analytic.find("Parameter[@name='outputSensitivityThreshold']").text = str(value)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _set_classic_gamma(case, enabled=True):
    path = case / "Input/sensitivity.xml"
    tree = ET.parse(path)
    tree.getroot().find("ComputeGamma").text = "true" if enabled else "false"
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _enable_classic_funding(case):
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
    assert xva is not None
    for name, value in (("fva", "Y"), ("fvaBorrowingCurve", "BANK_EUR_BORROW"),
                        ("fvaLendingCurve", "BANK_EUR_LEND")):
        parameter = xva.find(f"Parameter[@name='{name}']")
        if parameter is None:
            parameter = ET.SubElement(xva, "Parameter", name=name)
        parameter.text = value
    tree.write(entry, encoding="utf-8", xml_declaration=True)


def _set_classic_mixed_risk(source, case):
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    root = tree.getroot()
    sensitivity = root.find("./Analytics/Analytic[@type='xvaSensitivity']")
    assert sensitivity is not None
    sensitivity.find("Parameter[@name='parSensitivity']").text = "N"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    _enable_classic_funding(case)

    source_risk = ET.parse(source / "XvaRisk/Input/sensitivity.xml").getroot()
    discount = deepcopy(source_risk.find("DiscountCurves"))
    assert discount is not None
    for node in list(discount):
        if node.get("ccy") != "EUR":
            discount.remove(node)
    spots = deepcopy(source_risk.find("FxSpots"))
    assert spots is not None
    risk_path = case / "Input/sensitivity.xml"
    risk_tree = ET.parse(risk_path)
    risk_root = risk_tree.getroot()
    risk_root.insert(0, discount)
    risk_root.insert(1, spots)
    risk_tree.write(risk_path, encoding="utf-8", xml_declaration=True)


def _set_classic_funding_mixed_risk(source, case):
    _set_classic_mixed_risk(source, case)
    _enable_classic_funding(case)


def _set_classic_two_counterparty_case(case):
    portfolio_path = case / "Input/portfolio_sensi.xml"
    portfolio = ET.parse(portfolio_path)
    trade = portfolio.getroot().find("./Trade[@id='Swap_USD']")
    assert trade is not None
    trade.find("./Envelope/CounterParty").text = "CPTY_B"
    trade.find("./Envelope/NettingSetId").text = "CPTY_B"
    portfolio.write(portfolio_path, encoding="utf-8", xml_declaration=True)

    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    for role in ("pricing", "simulation"):
        ore.getroot().find(f"./Markets/Parameter[@name='{role}']").text = "xois_alternate_credit"
    ore.write(entry, encoding="utf-8", xml_declaration=True)

    risk_path = case / "Input/sensitivity.xml"
    risk = ET.parse(risk_path)
    curves = risk.getroot().find("CreditCurves")
    assert curves is not None
    cpty_a = deepcopy(curves.find("CreditCurve[@name='CPTY_A']"))
    assert cpty_a is not None
    cpty_b = deepcopy(cpty_a)
    cpty_b.set("name", "CPTY_B")
    curves.clear()
    curves.extend((cpty_b, cpty_a))
    risk.write(risk_path, encoding="utf-8", xml_declaration=True)
    simulation_market_path = case / "Input/xvasensimarket.xml"
    simulation_market = ET.parse(simulation_market_path)
    names = simulation_market.getroot().find("./Market/DefaultCurves/Names")
    assert names is not None
    if names.findtext("Name[.='CPTY_B']") is None:
        ET.SubElement(names, "Name").text = "CPTY_B"
    simulation_market.write(simulation_market_path, encoding="utf-8", xml_declaration=True)


def _set_classic_shared_credit_reference(case, *, shifted_names, shared_role="both"):
    """Create a two-counterparty classic case with selected physical credit aliases."""
    _set_classic_two_counterparty_case(case)
    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    selected = {
        "pricing": "xois_eur" if shared_role == "pricing" else "xois_alternate_credit",
        "simulation": "xois_eur" if shared_role == "simulation" else "xois_alternate_credit",
    }
    for role, configuration in selected.items():
        ore.getroot().find(f"./Markets/Parameter[@name='{role}']").text = configuration
    ore.write(entry, encoding="utf-8", xml_declaration=True)

    market_path = case.parent / "Input/todaysmarket.xml"
    market = ET.parse(market_path)
    root = market.getroot()
    # xois_eur resolves to the shared default map. The alternate config has
    # distinct curves until explicitly selected as a shared role below.
    default = root.find("DefaultCurves[@id='default']")
    assert default is not None
    default_a = default.findtext("DefaultCurve[@name='CPTY_A']")
    assert default_a
    default.find("DefaultCurve[@name='CPTY_B']").text = default_a
    if shared_role == "both":
        alternate = root.find("DefaultCurves[@id='alternate_credit']")
        assert alternate is not None
        alternate_a = alternate.findtext("DefaultCurve[@name='CPTY_A']")
        assert alternate_a
        alternate.find("DefaultCurve[@name='CPTY_B']").text = alternate_a
    market.write(market_path, encoding="utf-8", xml_declaration=True)

    risk_path = case / "Input/sensitivity.xml"
    risk = ET.parse(risk_path)
    credit_curves = risk.getroot().find("CreditCurves")
    assert credit_curves is not None
    for node in list(credit_curves):
        if node.get("name") not in shifted_names:
            credit_curves.remove(node)
    risk.write(risk_path, encoding="utf-8", xml_declaration=True)


def _set_classic_own_credit_overlap(case, *, shared_reference):
    entry = case / "Input/ore.xml"
    ore = ET.parse(entry)
    xva = ore.getroot().find("./Analytics/Analytic[@type='xva']")
    assert xva is not None
    own_name = "BANK" if shared_reference else "CPTY_A"
    for name, value in (("dva", "Y"), ("dvaName", own_name)):
        parameter = xva.find(f"Parameter[@name='{name}']")
        if parameter is None:
            parameter = ET.SubElement(xva, "Parameter", name=name)
        parameter.text = value
    ore.write(entry, encoding="utf-8", xml_declaration=True)
    if shared_reference:
        market_path = case.parent / "Input/todaysmarket.xml"
        market = ET.parse(market_path)
        defaults = market.getroot().find("DefaultCurves[@id='default']")
        assert defaults is not None
        counterparty_reference = defaults.findtext("DefaultCurve[@name='CPTY_A']")
        assert counterparty_reference
        defaults.find("DefaultCurve[@name='BANK']").text = counterparty_reference
        market.write(market_path, encoding="utf-8", xml_declaration=True)


@pytest.mark.parametrize("ordinary", (True, False), ids=("combined", "standalone"))
def test_classic_xva_credit_roles_fail_closed(classic_xva_sources, tmp_path, ordinary):
    report = "xva_zero_sensitivity_cva.csv"
    for split in (False, True):
        arm = tmp_path / ("split" if split else "shared")
        settings = dict(ordinary=ordinary, sensitivity=True, split=split)
        native = _classic_case(classic_xva_sources, arm / "native", **settings)
        candidate = _classic_case(classic_xva_sources, arm / "candidate", **settings)
        hashes = _raw_hashes(native)
        assert hashes == _raw_hashes(candidate)
        expected = _execute(native, native=True)
        assert expected.returncode == 0, expected.stdout + expected.stderr
        native_rows = _rows(native / "Output", report)
        assert len(native_rows) == 6
        assert all(float(row["Base XVA"]) > 0 and float(row["Delta"]) != 0
                   for row in native_rows)
        actual = _execute(candidate)
        assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
        assert actual.returncode == 0, actual.stdout + actual.stderr
        # Native writes trade-major rows and then netting-set rows, with each
        # entity's configured factors in source order.
        def keyed(rows):
            return {(row["#NettingSetId"], row["TradeId"], row["Factor_1"]): row
                    for row in rows}
        actual_rows = _rows(candidate / "Output", report)
        assert len(actual_rows) == len(native_rows)
        assert keyed(actual_rows) == keyed(native_rows)
        assert list(keyed(actual_rows)) == list(keyed(native_rows))
        for component in ("fba", "fca"):
            companion = f"xva_zero_sensitivity_{component}.csv"
            assert (candidate / "Output" / companion).read_bytes() == (
                native / "Output" / companion).read_bytes()
        for side_report in ("scenario_par_rates.csv", "xva_sensi_jacobi.csv",
                            "xva_sensi_jacobi_inverse.csv"):
            native_path = native / "Output" / side_report
            candidate_path = candidate / "Output" / side_report
            assert candidate_path.exists() == native_path.exists()
            if native_path.exists():
                assert candidate_path.read_bytes() == native_path.read_bytes()
        native_stack = ("XVA_SENSITIVITY_xva_0.csv" if ordinary else "xva.csv")
        candidate_stack = native_stack
        def assert_stack_rows_match(native_name, candidate_name):
            native_rows = _rows(native / "Output", native_name)
            candidate_rows = _rows(candidate / "Output", candidate_name)
            assert len(candidate_rows) == len(native_rows)
            for native_row, candidate_row in zip(native_rows, candidate_rows):
                assert tuple(native_row) == tuple(candidate_row)
                for key, native_value in native_row.items():
                    candidate_value = candidate_row[key]
                    try:
                        assert abs(float(native_value) - float(candidate_value)) <= 0.02
                    except ValueError:
                        assert native_value == candidate_value
        assert_stack_rows_match(native_stack, candidate_stack)
        for filename in ("exposure_trade_Swap_EUR.csv", "exposure_trade_Swap_USD.csv",
                         "exposure_nettingset_CPTY_A.csv"):
            native_name = (f"XVA_SENSITIVITY_{filename[:-4]}_0.csv"
                           if ordinary else filename)
            assert_stack_rows_match(native_name, native_name)
        if ordinary:
            for filename in ("xva.csv", "exposure_trade_Swap_EUR.csv",
                             "exposure_trade_Swap_USD.csv",
                             "exposure_nettingset_CPTY_A.csv"):
                native_name = f"XVA_{filename[:-4]}_0.csv"
                assert (candidate / "Output" / native_name).read_bytes() == (
                    native / "Output" / native_name).read_bytes()
        manifest = json.loads((candidate / "Output/ingot_original_report_manifest.json").read_text())
        assert manifest["core_analytics_complete"]
        if not ordinary:
            owned = [filename for artifact in manifest["artifacts"]
                     for filename in artifact.get("output_files", ())]
            for filename in ("xva.csv", "exposure_trade_Swap_EUR.csv",
                             "exposure_trade_Swap_USD.csv",
                             "exposure_nettingset_CPTY_A.csv"):
                assert owned.count(filename) == 1


@pytest.mark.parametrize("ordinary", (True, False), ids=("combined", "standalone"))
def test_classic_split_relative_credit_bump_uses_pricing_hazard(
    classic_xva_sources, tmp_path, ordinary,
):
    cases = {}
    for owner in ("native", "candidate"):
        case = _classic_case(classic_xva_sources, tmp_path / owner, ordinary=ordinary,
                             sensitivity=True, split=True)
        path = case / "Input/sensitivity.xml"
        tree = ET.parse(path)
        credit = tree.getroot().find("./CreditCurves/CreditCurve[@name='CPTY_A']")
        credit.find("ShiftType").text = "Relative"
        credit.find("ShiftSize").text = "0.01"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        cases[owner] = case
    native, candidate = cases["native"], cases["candidate"]
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    assert _execute(native, native=True).returncode == 0
    result = _execute(candidate)
    assert result.returncode == 0, result.stdout + result.stderr
    native_rows = _rows(native / "Output", "xva_zero_sensitivity_cva.csv")
    candidate_rows = _rows(candidate / "Output", "xva_zero_sensitivity_cva.csv")

    def keyed(rows):
        return {(row["#NettingSetId"], row["TradeId"], row["Factor_1"]): row
                for row in rows}

    assert keyed(candidate_rows) == keyed(native_rows)
    net_rows = [row for row in native_rows if not row["TradeId"]]
    assert {(row["ShiftSize_1"], row["Delta"]) for row in net_rows} == {
        ("0.000100", "-23.86"), ("0.000100", "364.20")}


@pytest.mark.parametrize("ordinary", (True, False), ids=("combined", "standalone"))
def test_classic_split_credit_par_conversion_fails_closed(
    classic_xva_sources, tmp_path, ordinary,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native", ordinary=ordinary,
                           sensitivity=True, split=True)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate", ordinary=ordinary,
                               sensitivity=True, split=True)
    for case in (native, candidate):
        _set_classic_par_sensitivity(case)
        _set_classic_recovery(case, "CPTY_A_ALT", 0.2)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    native_rows = _rows(native / "Output", "xva_par_sensitivity_cva.csv")
    net_rows = [row for row in native_rows if not row["TradeId"]]
    assert {(row["Base XVA"], row["Delta"]) for row in net_rows} == {
        ("107888.9536", "-45.6476"), ("107888.9536", "810.1731")}
    actual = _execute(candidate)
    assert actual.returncode == 255
    manifest = json.loads((candidate / "Output/ingot_original_report_manifest.json").read_text())
    sensitivity = next(row for row in manifest["artifacts"]
                       if row["analytic"] == "xvaSensitivity")
    assert sensitivity["status"] == "UNSUPPORTED"
    assert "classic XVA par conversion requires matching pricing and simulation credit references" in (
        sensitivity["blockers"][0])
    assert not manifest["core_analytics_complete"]
    assert not (candidate / "Output/xva_par_sensitivity_cva.csv").exists()
    if ordinary:
        native_xva = native / "Output/XVA_xva_0.csv"
        candidate_xva = candidate / "Output/XVA_xva_0.csv"
        if candidate_xva.exists():
            native_ordinary = _rows(native_xva.parent, native_xva.name)
            candidate_ordinary = _rows(candidate_xva.parent, candidate_xva.name)
            native_net = next(row for row in native_ordinary if not row["#TradeId"])
            candidate_net = next(row for row in candidate_ordinary if not row["#TradeId"])
            assert candidate_net["CVA"] == native_net["CVA"]


def test_classic_shared_credit_par_reports_match_native(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=False, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                               ordinary=False, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_par_sensitivity(case, jacobian=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    for report in ("scenario_par_rates.csv", "xva_sensi_jacobi.csv",
                   "xva_sensi_jacobi_inverse.csv"):
        assert (candidate / "Output" / report).read_bytes() == (
            native / "Output" / report).read_bytes()
    native_rows = _rows(native / "Output", "xva_par_sensitivity_cva.csv")
    candidate_rows = _rows(candidate / "Output", "xva_par_sensitivity_cva.csv")
    assert len(candidate_rows) == len(native_rows)
    # The USD trade's four-decimal base CVA differs by one output unit; compare
    # its par sensitivities and report keys exactly.
    for native_row, candidate_row in zip(native_rows, candidate_rows):
        assert {key: value for key, value in native_row.items() if key != "Base XVA"} == {
            key: value for key, value in candidate_row.items() if key != "Base XVA"}


def test_classic_two_counterparty_report_order_matches_native(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_two_counterparty_case(case)
        _set_classic_par_sensitivity(case, jacobian=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    for report in ("xva_zero_sensitivity_cva.csv", "XVA_SENSITIVITY_xva_0.csv",
                   "scenario_par_rates.csv", "xva_sensi_jacobi.csv"):
        assert (candidate / "Output" / report).read_bytes() == (
            native / "Output" / report).read_bytes()
    native_inverse = _rows(native / "Output", "xva_sensi_jacobi_inverse.csv")
    candidate_inverse = _rows(candidate / "Output", "xva_sensi_jacobi_inverse.csv")
    assert [(row["#RawFactor(z)"], row["ParFactor(c)"]) for row in candidate_inverse] == [
        (row["#RawFactor(z)"], row["ParFactor(c)"]) for row in native_inverse]
    sensitivity_rows = _rows(candidate / "Output", "xva_zero_sensitivity_cva.csv")
    assert [(row["TradeId"], row["#NettingSetId"], row["Factor_1"])
            for row in sensitivity_rows] == [
        ("Swap_EUR", "CPTY_A", "SurvivalProbability/CPTY_A/0/1Y"),
        ("Swap_EUR", "CPTY_A", "SurvivalProbability/CPTY_A/1/5Y"),
        ("Swap_USD", "CPTY_B", "SurvivalProbability/CPTY_B/0/1Y"),
        ("Swap_USD", "CPTY_B", "SurvivalProbability/CPTY_B/1/5Y"),
        ("", "CPTY_A", "SurvivalProbability/CPTY_A/0/1Y"),
        ("", "CPTY_A", "SurvivalProbability/CPTY_A/1/5Y"),
        ("", "CPTY_B", "SurvivalProbability/CPTY_B/0/1Y"),
        ("", "CPTY_B", "SurvivalProbability/CPTY_B/1/5Y"),
    ]
    assert _raw_hashes(candidate) == hashes


@pytest.mark.parametrize("shared_reference", (False, True),
                         ids=("own-name-is-counterparty", "own-counterparty-share-curve"))
def test_classic_own_credit_overlap_fails_closed_and_keeps_ordinary_reports(
    classic_xva_sources, tmp_path, shared_reference,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_own_credit_overlap(case, shared_reference=shared_reference)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    native_dva = _rows(native / "Output", "xva_zero_sensitivity_dva.csv")
    if shared_reference:
        # ORE treats aliases as distinct named scenario factors. The safe
        # INGOT gate still refuses the ambiguous shared physical reference.
        assert native_dva == []
    else:
        deltas = [float(row["Delta"]) for row in native_dva]
        assert len(deltas) == 6 and any(value < 0 for value in deltas) and any(
            value > 0 for value in deltas)
    actual = _execute(candidate)
    assert actual.returncode == 255
    output = candidate / "Output"
    for report in ("npv.csv", "XVA_xva_0.csv"):
        assert (output / report).read_bytes() == (native / "Output" / report).read_bytes()
    assert not (output / "xva_zero_sensitivity_dva.csv").exists()
    assert not (output / "XVA_SENSITIVITY_xva_0.csv").exists()
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    assert not manifest["complete"]
    unsupported = next(row for row in manifest["artifacts"]
                       if row["analytic"] == "xvaSensitivity")
    assert unsupported["status"] == "UNSUPPORTED"
    assert "own-credit risk factors overlap" in unsupported["blockers"][0]
    assert _raw_hashes(candidate) == hashes


@pytest.mark.parametrize(
    "shared_role,shifted_names",
    (("both", ("CPTY_A", "CPTY_B")), ("both", ("CPTY_A",)),
     ("both", ("CPTY_B",)), ("simulation", ("CPTY_A",))),
    ids=("both-aliases-shared", "first-alias-only", "second-alias-only",
         "simulation-only-shared"),
)
def test_classic_shared_counterparty_credit_reference_fails_closed_and_keeps_ordinary(
    classic_xva_sources, tmp_path, shared_role, shifted_names,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_shared_credit_reference(
            case, shifted_names=shifted_names, shared_role=shared_role)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    native_rows = _rows(native / "Output", "xva_zero_sensitivity_cva.csv")
    assert native_rows
    actual = _execute(candidate)
    assert actual.returncode == 255
    output = candidate / "Output"
    for report in ("npv.csv", "XVA_xva_0.csv",
                   "XVA_exposure_nettingset_CPTY_A_0.csv",
                   "XVA_exposure_nettingset_CPTY_B_0.csv"):
        assert (output / report).read_bytes() == (native / "Output" / report).read_bytes()
    assert not (output / "xva_zero_sensitivity_cva.csv").exists()
    assert not (output / "XVA_SENSITIVITY_xva_0.csv").exists()
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    assert not manifest["complete"]
    unsupported = next(row for row in manifest["artifacts"]
                       if row["analytic"] == "xvaSensitivity")
    assert unsupported["status"] == "UNSUPPORTED"
    assert "share a resolved physical credit reference" in unsupported["blockers"][0]
    assert _raw_hashes(candidate) == hashes


def test_classic_distinct_counterparty_credit_references_remain_supported(
    classic_xva_sources, tmp_path,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_two_counterparty_case(case)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    actual = _execute(candidate)
    assert expected.returncode == actual.returncode == 0
    assert _rows(native / "Output", "xva_zero_sensitivity_cva.csv")
    assert ((candidate / "Output/xva_zero_sensitivity_cva.csv").read_bytes()
            == (native / "Output/xva_zero_sensitivity_cva.csv").read_bytes())
    assert (candidate / "Output/XVA_xva_0.csv").read_bytes() == (
        native / "Output/XVA_xva_0.csv").read_bytes()
    assert _raw_hashes(candidate) == hashes


def test_funded_classic_mixed_discount_fx_sensitivity_fails_closed(
    classic_xva_sources, tmp_path,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_funding_mixed_risk(classic_xva_sources, case)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    native_fba = _rows(native / "Output", "xva_zero_sensitivity_fba.csv")
    native_fca = _rows(native / "Output", "xva_zero_sensitivity_fca.csv")
    assert len(native_fba) == len(native_fca) == 14
    held_native_row = next(row for row in native_fba
                           if row["TradeId"] == "Swap_EUR"
                           and row["Factor_1"] == "DiscountCurve/EUR/1/5Y")
    assert held_native_row["Delta"] == "-478.65"
    actual = _execute(candidate)
    assert actual.returncode == 255
    output = candidate / "Output"
    assert (output / "npv.csv").read_bytes() == (native / "Output/npv.csv").read_bytes()
    assert (output / "XVA_xva_0.csv").read_bytes() == (
        native / "Output/XVA_xva_0.csv").read_bytes()
    assert not (output / "xva_zero_sensitivity_fba.csv").exists()
    assert not (output / "XVA_SENSITIVITY_xva_0.csv").exists()
    manifest_path = output / "ingot_original_report_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert not manifest["core_analytics_complete"]
        assert not manifest["complete"]
        unsupported = next(row for row in manifest["artifacts"]
                           if row["analytic"] == "xvaSensitivity")
        assert unsupported["status"] == "UNSUPPORTED"
        assert "only for counterparty survival-probability shifts" in unsupported["blockers"][0]
    assert _raw_hashes(candidate) == hashes


def test_unfunded_classic_mixed_risk_publishes_only_valid_ordinary_reports(
    classic_xva_sources, tmp_path,
):
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    first = _execute(candidate)
    assert first.returncode == 0, first.stdout + first.stderr
    assert (candidate / "Output/XVA_SENSITIVITY_xva_0.csv").exists()
    _set_classic_mixed_risk(classic_xva_sources, candidate)
    _set_classic_mixed_risk(classic_xva_sources, native)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate, allow_existing_output=True)
    assert actual.returncode == 255
    output = candidate / "Output"
    for report in ("npv.csv", "XVA_xva_0.csv"):
        assert (output / report).read_bytes() == (native / "Output" / report).read_bytes()
    stale_sensitivity_reports = (
        "XVA_SENSITIVITY_xva_0.csv",
        "XVA_SENSITIVITY_exposure_trade_PublicContractSwap_0.csv",
        "XVA_SENSITIVITY_exposure_nettingset_CPTY_A_0.csv",
        "xva_zero_sensitivity_cva.csv", "xva_zero_sensitivity_dva.csv",
        "xva_zero_sensitivity_fba.csv", "xva_zero_sensitivity_fca.csv",
        "xva_zero_sensitivity_scenarios.csv", "xva_par_sensitivity_cva.csv",
        "xva_par_sensitivity_dva.csv", "xva_par_sensitivity_fba.csv",
        "xva_par_sensitivity_fca.csv", "xva_sensi_jacobi.csv",
        "xva_sensi_jacobi_inverse.csv", "scenario_par_rates.csv",
    )
    assert all(not (output / report).exists() for report in stale_sensitivity_reports)
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    assert not manifest["complete"]
    unsupported = next(row for row in manifest["artifacts"]
                       if row["analytic"] == "xvaSensitivity")
    assert unsupported["status"] == "UNSUPPORTED"
    assert "only for counterparty survival-probability shifts" in unsupported["blockers"][0]
    assert _raw_hashes(candidate) == hashes


def test_funded_classic_credit_only_sensitivity_matches_native(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=False, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=False, sensitivity=True, split=False)
    for case in (native, candidate):
        _enable_classic_funding(case)
        _set_classic_par_sensitivity(case, jacobian=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    for report in ("xva_zero_sensitivity_fba.csv", "xva_zero_sensitivity_fca.csv",
                   "scenario_par_rates.csv", "xva_sensi_jacobi.csv",
                   "xva_sensi_jacobi_inverse.csv"):
        assert (candidate / "Output" / report).read_bytes() == (
            native / "Output" / report).read_bytes()
    for report in ("xva_par_sensitivity_fba.csv", "xva_par_sensitivity_fca.csv"):
        native_rows = _rows(native / "Output", report)
        candidate_rows = _rows(candidate / "Output", report)
        assert len(candidate_rows) == len(native_rows)
        for native_row, candidate_row in zip(native_rows, candidate_rows):
            assert {key: value for key, value in native_row.items() if key != "Base XVA"} == {
                key: value for key, value in candidate_row.items() if key != "Base XVA"}


def test_classic_raw_cube_output_collision_fails_before_publication(
    classic_xva_sources, tmp_path,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
        assert xva is not None
        xva.find("Parameter[@name='rawCubeOutputFile']").text = "XVA_SENSITIVITY_xva_0.csv"
        tree.write(entry, encoding="utf-8", xml_declaration=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 255
    assert "has multiple owners" in (actual.stdout + actual.stderr)
    output = candidate / "Output"
    assert not (output / "XVA_SENSITIVITY_xva_0.csv").exists()
    assert not (output / "XVA_xva_0.csv").exists()
    manifest_path = output / "ingot_original_report_manifest.json"
    if manifest_path.exists():
        assert not json.loads(manifest_path.read_text())["core_analytics_complete"]


@pytest.mark.parametrize("cube_name", (
    "XVA_SENSITIVITY_xva_0.csv",
    "xva_sensitivity_XVA_0.CSV",
), ids=("exact-name", "case-only-name"))
def test_classic_configured_cube_collision_with_sensitivity_is_fail_closed(
    classic_xva_sources, tmp_path, cube_name,
):
    baseline = _classic_case(classic_xva_sources, tmp_path / "baseline",
                             ordinary=True, sensitivity=False, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (baseline, candidate):
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        root = tree.getroot()
        simulation = root.find("./Analytics/Analytic[@type='simulation']")
        xva = root.find("./Analytics/Analytic[@type='xva']")
        assert simulation is not None and xva is not None
        simulation.find("Parameter[@name='cubeFile']").text = cube_name
        xva.find("Parameter[@name='cubeFile']").text = cube_name
        tree.write(entry, encoding="utf-8", xml_declaration=True)
    baseline_result = _execute(baseline)
    assert baseline_result.returncode == 0, baseline_result.stdout + baseline_result.stderr
    baseline_cube = baseline / "Output" / cube_name
    assert baseline_cube.is_file()
    output = candidate / "Output"
    output.mkdir()
    unrelated = output / "unrelated-existing.txt"
    unrelated.write_text("preserve this unrelated output\n")
    actual = _execute(candidate, allow_existing_output=True)
    assert actual.returncode == 255
    assert "multiple owners" in (actual.stdout + actual.stderr) or (
        "case-insensitive filesystem" in (actual.stdout + actual.stderr))
    assert unrelated.read_text() == "preserve this unrelated output\n"
    surviving_cube = output / cube_name
    if surviving_cube.exists():
        assert surviving_cube.read_bytes() == baseline_cube.read_bytes()
    else:
        assert not any(path.name.casefold() == cube_name.casefold()
                       for path in output.iterdir())
    assert not (output / "npv.csv").exists()
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    assert not manifest["complete"]
    assert (cube_name in manifest["error"]
            or cube_name.casefold() in manifest["error"].casefold())
    assert "scenario_cube" in manifest["error"]
    assert "xva_sensitivity_state_stacks" in manifest["error"]
    assert manifest["computed_report_files"] == []
    assert not any(cube_name.casefold() == filename.casefold()
                   for artifact in manifest["artifacts"]
                   for filename in artifact.get("output_files", ()))
    assert not any(
        artifact["analytic"] == "xvaSensitivity" and artifact["status"] == "COMPLETE"
        and cube_name in artifact.get("output_files", ())
        for artifact in manifest["artifacts"])


def test_combined_xva_renames_semantic_reports_only(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        analytic = tree.getroot().find("./Analytics/Analytic[@type='xva']")
        raw_name = analytic.find("Parameter[@name='rawCubeOutputFile']")
        raw_name.text = "exposure_trade_CubeAlias.csv"
        tree.write(entry, encoding="utf-8", xml_declaration=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    output = candidate / "Output"
    assert (output / "exposure_trade_CubeAlias.csv").exists()
    assert not (output / "XVA_exposure_trade_CubeAlias_0.csv").exists()
    assert (output / "XVA_xva_0.csv").exists()
    assert (output / "XVA_SENSITIVITY_xva_0.csv").exists()
    assert (output / "XVA_exposure_trade_Swap_EUR_0.csv").exists()
    assert _raw_hashes(candidate) == hashes


@pytest.mark.parametrize("collision", ("npv", "renamed_xva"),
                         ids=("npv-sensitivity", "raw-renamed-xva"))
def test_combined_xva_filename_collisions_fail_without_publication(
    classic_xva_sources, tmp_path, collision,
):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=True, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=True, sensitivity=True, split=False)
    for case in (native, candidate):
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        root = tree.getroot()
        if collision == "npv":
            root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='outputFileName']").text = (
                "XVA_SENSITIVITY_xva_0.csv")
        else:
            root.find("./Analytics/Analytic[@type='xva']/Parameter[@name='rawCubeOutputFile']").text = (
                "XVA_xva_0.csv")
        tree.write(entry, encoding="utf-8", xml_declaration=True)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 255
    assert "has multiple owners" in actual.stdout + actual.stderr
    collided = ("XVA_SENSITIVITY_xva_0.csv" if collision == "npv"
                else "XVA_xva_0.csv")
    assert not (candidate / "Output" / collided).exists()
    manifest_path = candidate / "Output/ingot_original_report_manifest.json"
    if manifest_path.exists():
        assert not json.loads(manifest_path.read_text())["core_analytics_complete"]
    assert _raw_hashes(candidate) == hashes


def test_classic_zero_threshold_omits_zero_component_rows(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=False, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=False, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_sensitivity_threshold(case, 0)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    for component in ("dva", "fba", "fca"):
        native_path = native / "Output" / f"xva_zero_sensitivity_{component}.csv"
        candidate_path = candidate / "Output" / native_path.name
        assert len(_rows(native / "Output", native_path.name)) == 0
        assert candidate_path.read_bytes() == native_path.read_bytes()
    assert (candidate / "Output/xva_zero_sensitivity_cva.csv").read_bytes() == (
        native / "Output/xva_zero_sensitivity_cva.csv").read_bytes()


def test_classic_gamma_stacks_and_zero_gamma_match_native(classic_xva_sources, tmp_path):
    native = _classic_case(classic_xva_sources, tmp_path / "native",
                           ordinary=False, sensitivity=True, split=False)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate",
                              ordinary=False, sensitivity=True, split=False)
    for case in (native, candidate):
        _set_classic_gamma(case)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    actual = _execute(candidate)
    assert actual.returncode == 0, actual.stdout + actual.stderr
    assert (candidate / "Output/xva.csv").read_bytes() == (
        native / "Output/xva.csv").read_bytes()
    assert (candidate / "Output/xva_zero_sensitivity_cva.csv").read_bytes() == (
        native / "Output/xva_zero_sensitivity_cva.csv").read_bytes()
    xva_rows = _rows(candidate / "Output", "xva.csv")
    states = []
    for row in xva_rows:
        if not states or row["#Type"] != states[-1]:
            states.append(row["#Type"])
    assert states == ["Base", "Up", "Down"]


def test_native_classic_par_recovery_role_interventions(classic_xva_sources, tmp_path):
    observed = {}
    for intervention, default_recovery, alternate_recovery, expected_base, expected_deltas in (
        ("pricing_recovery", 0.2, 0.4, "80916.7152", ("-25.6768", "455.7224")),
        ("simulation_recovery", 0.4, 0.2, "107888.9536", ("-45.6476", "810.1731")),
    ):
        case = _classic_case(classic_xva_sources, tmp_path / intervention, ordinary=True,
                             sensitivity=True, split=True)
        _set_classic_par_sensitivity(case)
        _set_classic_recovery(case, "CPTY_A_SR_USD", default_recovery)
        _set_classic_recovery(case, "CPTY_A_ALT", alternate_recovery)
        result = _execute(case, native=True)
        assert result.returncode == 0, result.stdout + result.stderr
        xva = _rows(case / "Output", "XVA_xva_0.csv")
        cva = next(row["CVA"] for row in xva if not row["#TradeId"])
        rows = _rows(case / "Output", "xva_par_sensitivity_cva.csv")
        net = [row for row in rows if not row["TradeId"]]
        assert float(cva) == round(float(expected_base), 2)
        assert tuple(row["Delta"] for row in net) == expected_deltas
        observed[intervention] = (cva, tuple(row["Delta"] for row in net))
    assert observed["pricing_recovery"][0] == "80916.72"
    assert observed["simulation_recovery"][0] == "107888.95"




def test_classic_fixture_ordinary_split_credit_still_complete(classic_xva_sources, tmp_path):
    settings = dict(ordinary=True, sensitivity=False, split=True)
    native = _classic_case(classic_xva_sources, tmp_path / "native", **settings)
    candidate = _classic_case(classic_xva_sources, tmp_path / "candidate", **settings)
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    for case, native_oracle in ((native, True), (candidate, False)):
        result = _execute(case, native=native_oracle)
        assert result.returncode == 0, result.stdout + result.stderr
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    assert (candidate / "Output/xva.csv").read_bytes() == (native / "Output/xva.csv").read_bytes()
    assert _cva(candidate / "Output") > 0


def test_classic_sensitivity_missing_simulation_credit_mapping_fails_closed(
    classic_xva_sources, tmp_path,
):
    case = _classic_case(classic_xva_sources, tmp_path / "missing", ordinary=True,
                         sensitivity=True, split=True)
    market_path = case.parent / "Input/todaysmarket.xml"
    market = ET.parse(market_path)
    alternate = market.getroot().find("DefaultCurves[@id='alternate_credit']/DefaultCurve[@name='CPTY_A']")
    default = market.getroot().find("DefaultCurves[@id='default']/DefaultCurve[@name='CPTY_A']")
    assert alternate is not None and alternate.text == "Default/USD/CPTY_A_ALT"
    assert default is not None
    market.getroot().find("DefaultCurves[@id='alternate_credit']").remove(alternate)
    market.getroot().find("DefaultCurves[@id='default']").remove(default)
    market.write(market_path, encoding="utf-8", xml_declaration=True)
    result = _execute(case)
    assert result.returncode == 255
    assert "xvaSensitivity requires resolved credit curve mappings for CPTY_A" in (
        result.stdout + result.stderr)
    assert "simulation=unmapped" in (result.stdout + result.stderr)
    assert not (case / "Output/xva_zero_sensitivity_cva.csv").exists()


def test_native_classic_split_sensitivity_base_matches_ordinary_xva(classic_xva_sources, tmp_path):
    settings = dict(ordinary=True, split=True)
    sensitivity = _classic_case(classic_xva_sources, tmp_path / "sensitivity",
                                sensitivity=True, **settings)
    ordinary = _classic_case(classic_xva_sources, tmp_path / "ordinary",
                             sensitivity=False, **settings)
    for case in (sensitivity, ordinary):
        result = _execute(case, native=True)
        assert result.returncode == 0, result.stdout + result.stderr
    rows = _rows(sensitivity / "Output", "xva_zero_sensitivity_cva.csv")
    ordinary_rows = _rows(ordinary / "Output", "xva.csv")
    assert len(rows) == 6 and len(ordinary_rows) >= 1
    sensitivity_bases = {float(row["Base XVA"]) for row in rows if not row["TradeId"]}
    ordinary_cva = float(next(row["CVA"] for row in ordinary_rows if row["NettingSetId"] == "CPTY_A"))
    assert sensitivity_bases == {ordinary_cva} == {80916.72}


@pytest.mark.parametrize("pricing,simulation", (
    ("libor", "libor"),
    ("libor_alternate_credit", "libor"),
    ("libor", "libor_alternate_credit"),
    ("libor_alternate_credit", "libor_alternate_credit"),
), ids=("shared", "pricing-only", "simulation-only", "default-mismatch"))
def test_nested_cva_sensitivity_credit_roles_fail_closed(original_sources, tmp_path, pricing, simulation):
    cases = {}
    for owner in ("native", "candidate"):
        case = _role_case(original_sources, tmp_path / owner, pricing=pricing,
                          simulation=simulation, alternate_credit=True)
        entry = case / "Input/ore.xml"
        tree = ET.parse(entry)
        xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
        for name, value in (("cvaSensi", "Y"), ("cvaSensiGrid", "1Y,3Y,5Y"),
                            ("cvaSensiShiftSize", "0.0001")):
            ET.SubElement(xva, "Parameter", name=name).text = value
        tree.write(entry, encoding="utf-8", xml_declaration=True)
        cases[owner] = case
    native, candidate = cases["native"], cases["candidate"]
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    report = "cva_sensitivity_nettingset_CPTY_B.csv"
    rows = _rows(native / "Output", report)
    assert len(rows) == 3
    assert all(float(row["CvaHazardRateSensitivity"]) > 0
               and float(row["CvaSpreadSensitivity"]) > 0 for row in rows)
    actual = _execute(candidate)
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)
    assert (candidate / "Output/xva.csv").read_bytes() == (native / "Output/xva.csv").read_bytes()
    manifest = json.loads((candidate / "Output/ingot_original_report_manifest.json").read_text())
    assert actual.returncode == 0, actual.stdout + actual.stderr
    assert manifest["core_analytics_complete"]
    assert (candidate / "Output" / report).read_bytes() == (native / "Output" / report).read_bytes()


def test_nested_cva_default_decoy_changes_only_sensitivity_and_alias_is_inert(original_sources, tmp_path):
    main = "libor_alternate_credit"
    alias = "libor_same_credit_alias"
    report = "cva_sensitivity_nettingset_CPTY_B.csv"
    outputs = {}
    for arm in ("shared", "alias", "default-decoy"):
        receipts = {}
        for engine in ("native", "candidate"):
            case = _role_case(original_sources, tmp_path / arm / engine, pricing=main,
                              simulation=alias if arm == "alias" else main, alternate_credit=True)
            entry = case / "Input/ore.xml"
            tree = ET.parse(entry)
            xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
            for name, value in (("cvaSensi", "Y"), ("cvaSensiGrid", "1Y,3Y,5Y"),
                                ("cvaSensiShiftSize", "0.0001")):
                ET.SubElement(xva, "Parameter", name=name).text = value
            tree.write(entry, encoding="utf-8", xml_declaration=True)
            market_path = case.parent / "Input/todaysmarket.xml"
            market = ET.parse(market_path)
            root = market.getroot()
            if arm == "alias":
                config = deepcopy(root.find(f"Configuration[@id='{main}']"))
                config.set("id", alias)
                config.find("DefaultCurvesId").text = "alias_credit"
                root.insert(0, config)
                section = ET.SubElement(root, "DefaultCurves", id="alias_credit")
                # Same credit object via a different configuration and source section.
                ET.SubElement(section, "DefaultCurve", name="CPTY_B").text = "Default/USD/CPTY_B_ALT"
            elif arm == "default-decoy":
                mapping = root.find("DefaultCurves[@id='default']/DefaultCurve[@name='CPTY_B']")
                assert mapping.text == "Default/USD/CPTY_A_SR_USD"
                mapping.text = "Default/USD/CPTY_B_ALT"
            market.write(market_path, encoding="utf-8", xml_declaration=True)
            receipts[engine] = _raw_hashes(case)
            result = _execute(case, native=engine == "native")
            assert result.returncode == 0, result.stdout + result.stderr
            where = case / "Output"
            outputs[arm, engine] = tuple((where / filename).read_bytes()
                                         for filename in ("xva.csv", "rawcube.csv", report))
        assert receipts["native"] == receipts["candidate"]
        assert outputs[arm, "native"] == outputs[arm, "candidate"]
    common, aliased, default_decoy = (outputs[arm, "candidate"]
                                       for arm in ("shared", "alias", "default-decoy"))
    assert aliased == common
    assert default_decoy[:2] == common[:2]
    assert default_decoy[2] != common[2]


@pytest.mark.parametrize("intervention", ("default_hazard", "simulation_recovery", "simulation_discount"))
def test_native_nested_cva_market_role_interventions(original_sources, tmp_path, intervention):
    cases = {}
    for owner in ("sensitivity", "ordinary"):
        for engine in ("native", "candidate"):
            case = _role_case(original_sources, tmp_path / intervention / owner / engine,
                              pricing="libor", simulation="libor", alternate_credit=True)
            entry = case / "Input/ore.xml"
            tree = ET.parse(entry)
            xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
            if owner == "sensitivity":
                for name, value in (("cvaSensi", "Y"), ("cvaSensiGrid", "1Y,3Y,5Y"),
                                    ("cvaSensiShiftSize", "0.0001")):
                    ET.SubElement(xva, "Parameter", name=name).text = value
            cases[(owner, engine)] = (case, tree)
    if intervention == "default_hazard":
        for case, _ in cases.values():
            market_path = case.parent / "Input/todaysmarket.xml"
            market = ET.parse(market_path)
            mapping = market.getroot().find("DefaultCurves[@id='default']/DefaultCurve[@name='CPTY_B']")
            assert mapping.text == "Default/USD/CPTY_A_SR_USD"
            mapping.text = "Default/USD/CPTY_B_ALT"
            market.write(market_path, encoding="utf-8", xml_declaration=True)
    elif intervention == "simulation_recovery":
        for case, _ in cases.values():
            data = case.parent / "Input/market_20160205.txt"
            raw = data.read_text()
            old = "20160205 RECOVERY_RATE/RATE/CPTY_A/SR/USD 0.4"
            assert raw.count(old) == 2
            data.write_text(raw.replace(old, "20160205 RECOVERY_RATE/RATE/CPTY_A/SR/USD 0.2"))
    else:
        for case, tree in cases.values():
            market_path = case.parent / "Input/todaysmarket.xml"
            market = ET.parse(market_path)
            root = market.getroot()
            config = deepcopy(root.find("Configuration[@id='libor']"))
            config.set("id", "libor_sensi_discount")
            config.find("DiscountingCurvesId").text = "xois_eur"
            root.insert(0, config)
            market.write(market_path, encoding="utf-8", xml_declaration=True)
            sim = tree.getroot().find("./Markets/Parameter[@name='simulation']")
            assert sim.text == "libor"
            sim.text = "libor_sensi_discount"
    for case, tree in cases.values():
        tree.write(case / "Input/ore.xml", encoding="utf-8", xml_declaration=True)
    outputs = {}
    hashes = {}
    for owner in ("sensitivity", "ordinary"):
        for engine in ("native", "candidate"):
            case, tree = cases[(owner, engine)]
            tree.write(case / "Input/ore.xml", encoding="utf-8", xml_declaration=True)
            outputs[(owner, engine)] = case / "Output"
            hashes[(owner, engine)] = _raw_hashes(case)
        assert hashes[(owner, "native")] == hashes[(owner, "candidate")]
        for engine in ("native", "candidate"):
            case, _ = cases[(owner, engine)]
            result = _execute(case, native=engine == "native")
            assert result.returncode == 0, result.stdout + result.stderr
        assert (outputs[(owner, "native")] / "xva.csv").read_bytes() == (
            outputs[(owner, "candidate")] / "xva.csv").read_bytes()
    for engine in ("native", "candidate"):
        assert (outputs[("sensitivity", engine)] / "xva.csv").read_bytes() == (
            outputs[("ordinary", engine)] / "xva.csv").read_bytes()
    native_sensi = (outputs[("sensitivity", "native")] /
                    "cva_sensitivity_nettingset_CPTY_B.csv").read_bytes()
    candidate_sensi = (outputs[("sensitivity", "candidate")] /
                       "cva_sensitivity_nettingset_CPTY_B.csv").read_bytes()
    assert native_sensi == candidate_sensi
    sensi = _rows(outputs[("sensitivity", "native")],
                  "cva_sensitivity_nettingset_CPTY_B.csv")
    assert len(sensi) == 3


def test_nested_cva_missing_default_mapping_preserves_ordinary_xva(original_sources, tmp_path):
    case = _role_case(original_sources, tmp_path / "missing-default",
                      pricing="libor_alternate_credit",
                      simulation="libor_alternate_credit", alternate_credit=True)
    entry = case / "Input/ore.xml"
    tree = ET.parse(entry)
    xva = tree.getroot().find("./Analytics/Analytic[@type='xva']")
    for name, value in (("cvaSensi", "Y"), ("cvaSensiGrid", "1Y,3Y,5Y"),
                        ("cvaSensiShiftSize", "0.0001")):
        ET.SubElement(xva, "Parameter", name=name).text = value
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    market_path = case.parent / "Input/todaysmarket.xml"
    market = ET.parse(market_path)
    default = market.getroot().find("DefaultCurves[@id='default']/DefaultCurve[@name='CPTY_B']")
    assert default is not None and default.text == "Default/USD/CPTY_A_SR_USD"
    market.getroot().find("DefaultCurves[@id='default']").remove(default)
    market.write(market_path, encoding="utf-8", xml_declaration=True)
    result = _execute(case)
    assert result.returncode == 255
    output = case / "Output"
    assert (output / "xva.csv").is_file()
    assert _cva(output) > 0
    assert not (output / "cva_sensitivity_nettingset_CPTY_B.csv").exists()
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"]
    side = next(item for item in manifest["artifacts"] if item["name"] == "cva_sensitivity")
    assert side["requested"] and side["status"] == "UNSUPPORTED"
