"""Build ActualDate closeouts from original XML, with independent ORE at the same inputs."""
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.exposure_calendar_guard import exposure_calendar_preflight
from ingot.adapters.original_cli_publisher import MANIFEST_FILENAME
from ingot.adapters.report_inputs.exposure_ccs_actual_date_transport import build_paired_actual_date_transport
from ingot.conventions.calendar_adjustments import _isolated_cli_calendar_worker
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.simulation_artifacts import read_ore_npv_cube, read_ore_aggregation_scenario_data


_CUBE = "cube.csv.gz"
_SCENARIOS = "scenariodata.csv.gz"


@pytest.mark.parametrize("fixture,artifact", [("ActualPairBoth", "paired_actual_date_xva"),
                                             ("StickyPairNone", "paired_sticky_date_xva")])
def test_source_paired_actual_date_cli_matches_native_and_replays(tmp_path, fixture, artifact):
    source = os.environ.get("INGOT_CCS_NOLAG_BASE_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned ActualDate paired source and ORE executable")
    original = Path(source) / fixture / "Examples"
    cases = []
    for variant in ("ingot", "ore"):
        root = tmp_path / variant / "Examples"
        (root / "Case").mkdir(parents=True)
        shutil.copytree(original / "Input", root / "Input")
        case = root / "Case"
        shutil.copytree(original / "Case/Input", case / "Input")
        entry = case / "Input/pilot.xml"
        tree = ET.parse(entry)
        analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
        for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
            ET.SubElement(analytic, "Parameter", name=key).text = value
        tree.write(entry)
        cases.append(case)
    ingot, ore = cases
    entry = ingot / "Input/pilot.xml"
    assert entry.read_bytes() == (ore / "Input/pilot.xml").read_bytes()

    # Generate before native output exists; input tree contains no cubes.
    output = ingot / "Output"
    assert not output.exists() and not (ore / "Output").exists()
    one_pass = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert one_pass.returncode == 0, one_pass.stdout + one_pass.stderr
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    assert receipt["complete"]
    producer_id = receipt["generation_id"]
    one_pass_xva = next(row for row in receipt["artifacts"] if row["name"] == artifact)
    assert len(one_pass_xva["output_files"]) == 9
    assert "producer_generation_id" not in one_pass_xva

    expected = subprocess.run((executable, "Input/pilot.xml"), cwd=ore,
                              capture_output=True, text=True, timeout=90)
    assert expected.returncode == 0 and "ORE done." in expected.stdout, expected.stdout + expected.stderr
    native_output = ore / "Output"
    actual, native = [read_ore_npv_cube(path / _CUBE) for path in (output, native_output)]
    assert (actual.dates, actual.samples, actual.depth) == (native.dates, native.samples, 2)
    assert not actual.uses_double_precision and not actual.store_flows
    indices = [native.ids.index(t) for t in actual.ids]
    np.testing.assert_array_equal(actual.t0_values, native.t0_values[indices])
    np.testing.assert_array_equal(actual.values, native.values[indices])
    actual_agg, native_agg = [
        read_ore_aggregation_scenario_data(path / _SCENARIOS) for path in (output, native_output)
    ]
    assert actual_agg.keys == native_agg.keys
    np.testing.assert_allclose(actual_agg.values, native_agg.values, atol=1e-9, rtol=0)

    for name in ("npv.csv", *one_pass_xva["output_files"]):
        _assert_native_report(output, native_output, name)

    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    before = {name: (output / name).read_bytes() for name in (_CUBE, _SCENARIOS)}
    replay = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                            capture_output=True, text=True, timeout=90)
    assert replay.returncode == 255 and "published supported raw reports" in replay.stdout
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    xva = next(row for row in receipt["artifacts"] if row["name"] == "xva")
    assert xva["producer_generation_id"] == producer_id
    reports = xva["output_files"]
    assert len(reports) == 9
    for name in reports:
        _assert_native_report(output, native_output, name)
    assert before == {name: (output / name).read_bytes() for name in before}

    if fixture == "StickyPairNone":
        return

    # Other ActualDate payment modes need signed flows.
    simulation = tree.find("./Analytics/Analytic[@type='simulation']")
    simulation.find("./Parameter[@name='active']").text = "Y"
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = "NonePay"
    tree.find("Analytics").append(ET.parse(ore / "Input/pilot.xml").find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    protected = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        with pytest.raises(UnsupportedInputError, match="requires stored signed flows"):
            build_paired_actual_date_transport(entry)
    rejected = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert rejected.returncode != 0
    assert "requires stored signed flows" in rejected.stdout + rejected.stderr
    assert protected == {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}

    # No transport output configured: XVA still consumes the same in-memory run.
    tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = "BothPay"
    for kind, keys in (
        ("simulation", ("cubeFile", "aggregationScenarioDataFileName")),
        ("xva", ("cubeFile", "scenarioFile")),
    ):
        analytic = tree.find(f"./Analytics/Analytic[@type='{kind}']")
        for key in keys:
            analytic.remove(analytic.find(f"./Parameter[@name='{key}']"))
    tree.find("./Setup/Parameter[@name='outputPath']").text = "NoTransports"
    tree.write(entry)
    no_transports = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                                   capture_output=True, text=True, timeout=90)
    assert no_transports.returncode == 0, no_transports.stdout + no_transports.stderr
    no_transport_output = ingot / "NoTransports"
    assert not (no_transport_output / _CUBE).exists() and not (no_transport_output / _SCENARIOS).exists()
    for name in ("npv.csv", *reports):
        _assert_native_report(no_transport_output, native_output, name)


def _assert_native_report(output, native_output, name):
    actual, expected = ((directory / name).read_bytes() for directory in (output, native_output))
    if name == "rawcube.csv":
        def rows_by_trade(data):
            header, *lines = data.splitlines()
            by_trade = defaultdict(list)
            # The three fixture trade IDs contain no commas. Preserve every
            # byte and the row order within each trade.
            for line in lines:
                by_trade[line.split(b",", 1)[0]].append(line)
            return header, dict(by_trade)

        assert rows_by_trade(actual) == rows_by_trade(expected), name
    else:
        assert actual == expected, name

@pytest.mark.parametrize(("payment", "coupon_reset_holdout"), [
    ("BothPay", False), ("NonePay", False), ("WePay", False), ("TheyPay", False),
    ("NonePay", True),
], ids=["BothPay", "NonePay", "WePay", "TheyPay", "coupon-reset-holdout"])
def test_source_paired_actual_date_signed_depths_match_fresh_native(tmp_path, payment, coupon_reset_holdout):
    source = os.environ.get(
        "INGOT_CCS_NOLAG_BASE_ORACLE" if coupon_reset_holdout else "INGOT_CCS_NOLAG_FLOWS_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not (source and executable):
        pytest.skip("provide the pinned paired signed source and native ORE executable")
    original = Path(source) / ("ActualPairBoth" if coupon_reset_holdout else payment) / "Examples"
    cases = []
    for variant in ("ingot", "ore"):
        root = tmp_path / variant / "Examples"
        (root / "Case").mkdir(parents=True)
        shutil.copytree(original / "Input", root / "Input")
        case = root / "Case"
        shutil.copytree(original / "Case/Input", case / "Input")
        entry = case / "Input/pilot.xml"
        tree = ET.parse(entry)
        if coupon_reset_holdout:
            # Put the original first coupon/reset payments in the first
            # union-index gap instead of engineering a shortened principal leg.
            tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='storeFlows']").text = "Y"
            tree.find("./Analytics/Analytic[@type='xva']/Parameter[@name='mporCashFlowMode']").text = payment
            simulation_file = case / "Input/simulation_ccs.xml"
            simulation = ET.parse(simulation_file)
            simulation.find("./Parameters/Grid").text = "32,25W"
            simulation.write(simulation_file)
        analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
        for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
            ET.SubElement(analytic, "Parameter", name=key).text = value
        tree.write(entry)
        assert not (case / "Output").exists()
        cases.append(case)
    ingot, ore = cases
    assert (ingot / "Input/pilot.xml").read_bytes() == (ore / "Input/pilot.xml").read_bytes()
    expected = subprocess.run((executable, "Input/pilot.xml"), cwd=ore,
                              capture_output=True, text=True, timeout=90)
    assert expected.returncode == 0 and "ORE done." in expected.stdout, expected.stdout + expected.stderr
    one_pass = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                              capture_output=True, text=True, timeout=90)
    assert one_pass.returncode == 0, one_pass.stdout + one_pass.stderr
    output, native_output = ingot / "Output", ore / "Output"
    actual, native = [read_ore_npv_cube(path / _CUBE) for path in (output, native_output)]
    assert (actual.dates, actual.samples, actual.depth) == (native.dates, native.samples, 4)
    assert actual.store_flows and not actual.uses_double_precision
    ids = [native.ids.index(t) for t in actual.ids]
    assert np.count_nonzero(native.values[..., 2]) and np.count_nonzero(native.values[..., 3])
    if coupon_reset_holdout:
        assert np.all(np.any(native.values[..., 2:] != 0, axis=(1, 2, 3)))
        assert np.any(np.ptp(native.values[..., 2:], axis=2) != 0)
    np.testing.assert_array_equal(actual.t0_values, native.t0_values[ids])
    np.testing.assert_array_equal(actual.values, native.values[ids])
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    assert receipt["complete"]
    reports = next(row for row in receipt["artifacts"] if row["name"] == "paired_actual_date_xva")["output_files"]
    assert len(reports) == 9
    for name in ("npv.csv", *reports):
        _assert_native_report(output, native_output, name)


def test_actual_date_paired_sink_odd_source_path_slabs(tmp_path):
    """Independently price both rows on one real signed union-grid source."""
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs.exposure_ccs_xva_source import source_netting_contract
    from ingot.adapters.scenario_inputs.exposure_swap_mark_run import build_calibrated_swap_marks
    from ingot.adapters.scenario_inputs.exposure_swap_path_batches import price_batched_paired_swap_marks
    from ingot.adapters.scenario_inputs.exposure_swap_path_marks import price_portfolio_marks
    from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube

    selected = os.environ.get("INGOT_CCS_NOLAG_FLOWS_ORACLE")
    executable = os.environ.get("INGOT_STANDALONE_CCS_ORE_BIN")
    if not selected or not executable:
        pytest.skip("provide pinned signed paired source and native ORE executable")
    original = Path(selected) / "NonePay" / "Examples"
    cases = []
    for variant in ("ingot", "ore"):
        root = tmp_path / variant / "Examples"
        (root / "Case").mkdir(parents=True)
        shutil.copytree(original / "Input", root / "Input")
        case = root / "Case"
        shutil.copytree(original / "Case/Input", case / "Input")
        entry = case / "Input/pilot.xml"
        tree = ET.parse(entry)
        analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
        for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
            ET.SubElement(analytic, "Parameter", name=key).text = value
        tree.write(entry)
        simulation = case / "Input/simulation_ccs.xml"
        xml = ET.parse(simulation)
        xml.find("./Parameters/Grid").text = "32,25W"
        xml.find("./Parameters/Samples").text = "263"
        xml.write(simulation)
        cases.append(case)
    ingot, ore = cases
    entry = ingot / "Input/pilot.xml"
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        assembly = assemble_exposure_market(entry)
        contract = source_netting_contract(assembly, saved_cube_consumer=True)
        market_run, _, raw, stored = build_calibrated_swap_marks(
            assembly, contract.book, paired_actual_date=True)
        paired = market_run.generated_paths.closeout_grid
        dates = (assembly.asof, *paired.valuation_dates)
        positions = {day: i for i, day in enumerate(raw.dates)}
        default_rows = [positions[day] for day in dates]
        closeout_rows = [0, *(positions[day] for _, day in paired.valuation_to_close_out)]
        expected_default = stored.values.array[:, :, default_rows]
        expected_closeout = raw.marks.array[:, :, closeout_rows].astype(np.float32)
        expected_closeout[:, :, 0] = expected_default[:, :, 0]
        for width in (127, 257):
            default, closeout = price_batched_paired_swap_marks(assembly, market_run,
                contract.book, path_batch_size=width, price=price_portfolio_marks)
            assert isinstance(closeout, NativeRawCloseoutCube)
            assert default.dates == closeout.dates == dates
            assert default.path_ids == closeout.path_ids == tuple(range(263))
            assert default.identity == closeout.identity == stored.identity
            np.testing.assert_array_equal(default.values.array, expected_default)
            np.testing.assert_array_equal(closeout.marks.array, expected_closeout)
    # The installed-wheel ordinary public CLI uses its default slab width;
    # both signed cashflow depths and both price depths must match native.
    one = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                         capture_output=True, text=True, timeout=120)
    assert one.returncode == 0, one.stdout + one.stderr
    native = subprocess.run((executable, "Input/pilot.xml"), cwd=ore,
                            capture_output=True, text=True, timeout=120)
    assert native.returncode == 0 and "ORE done." in native.stdout, native.stdout + native.stderr
    output, native_output = ingot / "Output", ore / "Output"
    actual, expected = [read_ore_npv_cube(path / _CUBE) for path in (output, native_output)]
    assert (actual.dates, actual.samples, actual.depth) == (expected.dates, 263, 4)
    order = [expected.ids.index(t) for t in actual.ids]
    np.testing.assert_array_equal(actual.t0_values, expected.t0_values[order])
    # Direct full-union/slab comparison above is exact. The fresh pinned
    # native oracle has three specifically observed one-ULP default-depth
    # discrepancies on the odd-path holdout; do not relax other coordinates.
    native_values = expected.values[order]
    known = {("Funding-Reset", 8, 235, 0), ("Funding-Reset", 9, 225, 0),
             ("Funding-EUR-Hedge", 6, 51, 0)}
    for t, d, sample, depth in np.argwhere(actual.values != native_values):
        assert (actual.ids[t], d, sample, depth) in known
        want = native_values[t, d, sample, depth]
        assert abs(actual.values[t, d, sample, depth] - want) == abs(np.spacing(np.float32(want)))
    # Check the serialized ordinary producer against the exact full union
    # reference, regardless of native's independent round-off.
    source_order = [raw.trade_ids.index(t) for t in actual.ids]
    np.testing.assert_array_equal(actual.values[..., 0],
                                  expected_default[source_order, :, 1:].transpose(0, 2, 1))
    np.testing.assert_array_equal(actual.values[..., 1],
                                  expected_closeout[source_order, :, 1:].transpose(0, 2, 1))
    receipt = json.loads((output / MANIFEST_FILENAME).read_bytes())
    reports = next(row for row in receipt["artifacts"] if row["name"] == "paired_actual_date_xva")["output_files"]
    assert receipt["complete"] and len(reports) == 9
    for name in ("npv.csv", *reports):
        _assert_odd_source_native_report(output, native_output, name)
    tree = ET.parse(entry)
    tree.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "N"
    tree.find("Analytics").remove(tree.find("./Analytics/Analytic[@type='npv']"))
    tree.write(entry)
    before = {name: (output / name).read_bytes() for name in (_CUBE, _SCENARIOS, *reports)}
    replay = subprocess.run((sys.executable, "-m", "ingot", "Input/pilot.xml"), cwd=ingot,
                            capture_output=True, text=True, timeout=120)
    assert replay.returncode == 255 and "published supported raw reports" in replay.stdout
    assert before == {name: (output / name).read_bytes() for name in before}


def _assert_odd_source_native_report(actual, expected, name):
    import csv

    known = {
        "rawcube.csv": {
            (("Funding-Reset", "10", "226", "0"), "Value", "-1569.7783", "-1569.7782"),
            (("Funding-EUR-Hedge", "7", "52", "0"), "Value", "-499780.5938", "-499780.6250")},
        "netcube.csv": {
            (("CPTY_A", "7", "52", "0"), "Value", "-156374.3594", "-156374.3281")},
        "colva_nettingset_CPTY_A.csv": {
            (("2019-06-14",), "CollateralBalance", "37921.2768", "37921.2767")},
    }
    if name not in known:
        _assert_native_report(actual, expected, name)
        return
    keys = (("Date",) if name.startswith("colva") else ("#Id", "DateIndex", "Sample", "Depth"))
    def rows(root):
        with (root / name).open(newline="") as stream:
            values = list(csv.DictReader(stream))
        keyed = {tuple(row[key] for key in keys): row for row in values}
        assert len(values) == len(keyed)
        return keyed
    left, right = rows(actual), rows(expected)
    assert left.keys() == right.keys()
    for key, row in left.items():
        assert row.keys() == right[key].keys()
        for field, value in row.items():
            want = right[key][field]
            if value != want:
                assert (key, field, value, want) in known[name]


def test_forward_generated_population_matches_existing_signed_source(tmp_path):
    from ingot.adapters.ore_exposure_market import assemble_exposure_market
    from ingot.adapters.report_inputs.exposure_ccs_actual_date_transport import build_paired_actual_date_run
    source = os.environ.get("INGOT_CCS_NOLAG_FLOWS_ORACLE")
    if not source:
        pytest.skip("provide the real paired signed source")
    original = Path(source) / "WePay" / "Examples"
    staged = tmp_path / "Examples"
    shutil.copytree(original / "Input", staged / "Input")
    case = staged / "Case"
    shutil.copytree(original / "Case/Input", case / "Input")
    entry = case / "Input/pilot.xml"
    tree = ET.parse(entry)
    analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
    for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
        ET.SubElement(analytic, "Parameter", name=key).text = value
    tree.write(entry)
    with _isolated_cli_calendar_worker(), exposure_calendar_preflight(entry, "exposure_ccs_original"):
        assembly = assemble_exposure_market(entry)
        old = build_paired_actual_date_run(assembly)
        new = build_paired_actual_date_run(assembly, streaming_batch_size=3)
        assert new.market is None and new.default_cube.identity == old.default_cube.identity
        assert new.default_cube.values.array.tobytes() == old.default_cube.values.array.tobytes()
        assert new.raw_closeout.marks.array.tobytes() == old.raw_closeout.marks.array.tobytes()
        assert np.count_nonzero(new.flow_depths.values.array)
        from dataclasses import replace
        from ingot.adapters.report_inputs.exposure_ccs_streaming_population import require_streamed_scope
        policy = new.policy
        paired = policy.simulation.date_grid.close_out_grid
        raw = assembly.simulation_source.path.read_bytes()
        assert len(require_streamed_scope(new.contract, policy, paired, raw, 3)) == 5
        for bad in (replace(policy, mpor_mode="StickyDate"),
                    replace(policy, simulation=replace(policy.simulation, samples=2049))):
            with pytest.raises(UnsupportedInputError, match="compact source admission"):
                require_streamed_scope(new.contract, bad, paired, raw, 3)
        with pytest.raises(UnsupportedInputError, match="compact source admission"):
            require_streamed_scope(replace(new.contract, active_terms={}), policy, paired, raw, 3)
        with pytest.raises(UnsupportedInputError, match="compact source admission"):
            require_streamed_scope(new.contract, policy, paired, raw, 257)
        assert new.flow_depths.values.array.tobytes() == old.flow_depths.values.array.tobytes()
        for attr in ("trade_cube", "scenarios"):
            assert b"".join(getattr(new.transports(), attr).iter_bytes()) == b"".join(getattr(old.transports(), attr).iter_bytes())


def test_full_grid_ordinary_source_aggregation_only_limit_and_atomic_refusal(tmp_path):
    """Opt-in genuine 242×2048 one-trade source; aggregation alone triggers compact route."""
    selected = os.environ.get("INGOT_CCS_NOLAG_FLOWS_ORACLE")
    if not selected or os.environ.get("INGOT_RUN_FULL_GRID_PAIRED") != "1":
        pytest.skip("expensive full-grid acceptance needs the real signed source and explicit opt-in")
    original = Path(selected) / "WePay" / "Examples"
    root = tmp_path / "Examples"
    shutil.copytree(original / "Input", root / "Input")
    case = root / "Case"
    shutil.copytree(original / "Case/Input", case / "Input")
    entry = case / "Input/pilot.xml"
    tree = ET.parse(entry)
    analytic = ET.SubElement(tree.find("Analytics"), "Analytic", type="npv")
    for key, value in (("active", "Y"), ("baseCurrency", "EUR"), ("outputFileName", "npv.csv")):
        ET.SubElement(analytic, "Parameter", name=key).text = value
    tree.write(entry)
    portfolio = case / "Input/book.xml"
    tree = ET.parse(portfolio)
    for trade in list(tree.getroot()):
        if trade.get("id") != "Funding-NonReset":
            tree.getroot().remove(trade)
    assert len(tree.getroot()) == 1
    tree.write(portfolio)
    simulation = case / "Input/simulation_ccs.xml"
    tree = ET.parse(simulation)
    tree.find("./Parameters/Samples").text = "2048"
    tree.write(simulation)
    command = (sys.executable, "-m", "ingot", "Input/pilot.xml")
    ordinary = subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=180)
    assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
    output = case / "Output"
    cube = read_ore_npv_cube(output / _CUBE)
    assert cube.values.shape == (1, 242, 2048, 4)
    assert np.count_nonzero(cube.values[..., 2]) == 2048
    assert np.count_nonzero(cube.values[..., 3]) == 2048
    before = {}
    from hashlib import sha256
    for path in output.iterdir():
        if path.name.endswith((".csv", ".csv.gz")):
            before[path.name] = sha256(path.read_bytes()).hexdigest()
    tree.find("./Parameters/Samples").text = "2049"
    tree.write(simulation)
    rejected = subprocess.run(command, cwd=case, capture_output=True, text=True, timeout=90)
    assert rejected.returncode != 0
    assert "aggregation scenario dimensions exceed the selected source support" in rejected.stdout + rejected.stderr
    assert before == {name: sha256((output / name).read_bytes()).hexdigest() for name in before}
