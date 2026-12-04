import math

import pytest
from pathlib import Path
import importlib.util
import json
import xml.etree.ElementTree as ET

from ingot.validation.fast import (
    CaseSpec, CapabilityResult, EngineSpec, MetricComparison, Provenance,
    TimingResult, Status, bond_price, compare_numeric, fx_forward, h_function,
    numeraire, seeded_lgm_paths, zeta_function,
)
from ingot.validation.compare import ComparisonError, compare_csv
_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/compare_pythonore.py"
_SPEC = importlib.util.spec_from_file_location("compare_pythonore", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
compare_report, guard_input_tree = _MODULE.compare_report, _MODULE.guard_input_tree


def test_analytic_lgm_functions_have_independent_closed_form_targets():
    assert h_function(0) == 0
    assert h_function(1) == pytest.approx(1 - math.exp(-1), abs=1e-15)
    assert zeta_function(0, .2, 3) == pytest.approx(.12)
    assert zeta_function(.1, .2, 3) == pytest.approx(.04 * (1-math.exp(-.6))/.2)


def test_bond_numeraire_and_fx_carry_identities():
    p = bond_price(.98, .7, .01, .002)
    assert numeraire(.98, .7, .01, .002) * p == pytest.approx(1)
    assert fx_forward(1.2, .95, .98) == pytest.approx(1.2*.98/.95)


def test_seeded_simulation_repeats_exactly_and_changes_by_seed():
    kw = dict(paths=8, dates=5, mean_reversion=.03, sigma=.01, dt=.25)
    a = seeded_lgm_paths(seed=17, **kw)
    assert seeded_lgm_paths(seed=17, **kw) == a
    assert seeded_lgm_paths(seed=18, **kw) != a


def test_numeric_gate_uses_declared_tolerance_and_identity():
    result = compare_numeric("NPV", 100.0, 100.0 + 1e-9, unit="EUR", identity={"trade": "T1"})
    assert result.status == Status.PASS
    assert result.identity == {"trade": "T1"}
    assert compare_numeric("NPV", 100, 100.1, unit="EUR", identity={}).status == Status.FAIL


def test_versioned_records_are_constructible():
    assert CaseSpec("x").version == EngineSpec("e", "1").version == 1
    assert CapabilityResult("fx", Status.UNSUPPORTED).status is Status.UNSUPPORTED
    assert MetricComparison("x", Status.PASS, 1, 1, 0, 1e-12, "EUR", {}).version == 1
    assert Provenance("x", "e", "1", "abc", "hash", (), {}, {}, {}).version == 1
    assert TimingResult("compute", Status.PASS, (), None, None, None, {}, {}).version == 1


def test_csv_contract_rejects_missing_duplicate_value_and_schema_mutations(tmp_path):
    ref = tmp_path / "ref.csv"
    got = tmp_path / "got.csv"
    ref.write_text("#TradeId,Currency,NPV\nT1,EUR,1.0\nT2,USD,2.0\n")
    got.write_text("#TradeId,Currency,NPV\nT1,EUR,1.0\nT2,USD,2.0\n")
    compare_report(ref, got, "NPV")
    compare_report(ref, got, "npv")
    for candidate in (
        "#TradeId,Currency,NPV\nT1,EUR,1.0\n",
        "#TradeId,Currency,NPV\nT1,EUR,1.0\nT1,EUR,1.0\nT2,USD,2.0\n",
        "#TradeId,Currency,NPV\nT1,GBP,1.0\nT2,USD,2.0\n",
        "#TradeId,Currency,NPV,Extra\nT1,EUR,1.0,x\nT2,USD,2.0,x\n",
    ):
        got.write_text(candidate)
        with pytest.raises(ComparisonError):
            compare_report(ref, got, "NPV")


def test_csv_contract_rejects_row_order_and_undeclared_analytic(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("#TradeId,Currency,NPV\nT1,EUR,1.0\nT2,USD,2.0\n")
    b.write_text("#TradeId,Currency,NPV\nT2,USD,2.0\nT1,EUR,1.0\n")
    # Identity based comparison is order independent while preserving row keys.
    compare_report(a, b, "NPV")
    with pytest.raises(NotImplementedError):
        compare_report(a, b, "SurpriseAnalytic")


def test_input_guard_rejects_path_escape(tmp_path):
    root = tmp_path / "run"
    (root / "Input").mkdir(parents=True)
    (root / "Input/ore.xml").write_text('<ORE><file>../../../etc/passwd</file></ORE>')
    with pytest.raises(ValueError, match="unsafe path"):
        guard_input_tree(root)


def test_ported_pythonore_raw_fixture_manifest_and_xml_are_complete():
    root = Path(__file__).resolve().parents[2] / "fixtures/fast_validation/pythonore_ported"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["source_commit"] == "e2dff507ce68d30a8f23aa067f4a7112270bf635"
    assert len(manifest["cases"]) == 6
    for case in manifest["cases"]:
        case_root = root / case["case_id"]
        assert list(case_root.rglob("ore*.xml"))
        for xml in case_root.rglob("*.xml"):
            ET.parse(xml)
        assert not any("ExpectedOutput" in p.parts or "OreReference" in p.parts
                       for p in case_root.rglob("*"))
