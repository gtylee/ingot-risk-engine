"""Exercise CSA snapshot binding rejects mixed source generations."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.scenario_inputs.exposure_exercise_credit import (
    bind_exercise_csa_source, resolve_exercise_credit,
)


def _assembly(tmp_path, csa_name="netting.xml"):
    entrypoint = tmp_path / "run.xml"
    entrypoint.write_text(f'''<ORE><Setup><Parameter name="inputPath">.</Parameter></Setup><Analytics><Analytic type="xva">
        <Parameter name="active">Y</Parameter><Parameter name="cva">Y</Parameter>
        <Parameter name="csaFile">{csa_name}</Parameter>
        </Analytic></Analytics></ORE>''')
    return SimpleNamespace(entrypoint=entrypoint, report_request=read_ore_report_request(
        ET.parse(entrypoint).getroot()))


def _write_inactive(path: Path):
    path.write_text('''<NettingSetDefinitions><NettingSet>
        <NettingSetId>n1</NettingSetId><ActiveCSAFlag>false</ActiveCSAFlag>
        </NettingSet></NettingSetDefinitions>''')


def test_bound_csa_mutation_is_rejected_before_credit_calculation(tmp_path):
    assembly = _assembly(tmp_path)
    csa_path = tmp_path / "netting.xml"
    _write_inactive(csa_path)
    bound = bind_exercise_csa_source(assembly)
    assert bound.inactive_netting_sets == {"n1"}
    bound.assert_unchanged()
    csa_path.write_text(csa_path.read_text().replace("false", "true"))
    with pytest.raises(ValueError, match="CSA source changed"):
        bound.assert_unchanged()
    with pytest.raises(ValueError, match="CSA source changed"):
        resolve_exercise_credit(assembly, bound, {"n1"}, {"n1":"cp"}, ())


def test_csa_binding_rejects_duplicate_sets_and_external_path(tmp_path):
    assembly = _assembly(tmp_path)
    csa_path = tmp_path / "netting.xml"
    _write_inactive(csa_path)
    tree = ET.parse(csa_path)
    tree.getroot().append(tree.getroot()[0])
    tree.write(csa_path)
    with pytest.raises(ValueError, match="duplicate netting set"):
        bind_exercise_csa_source(assembly)
    with pytest.raises(ValueError, match="local CSA file"):
        bind_exercise_csa_source(_assembly(tmp_path, "../netting.xml"))


def test_missing_simulation_credit_role_fails_closed_without_pricing_fallback(tmp_path):
    assembly = _assembly(tmp_path)
    pricing_credit = SimpleNamespace(objects={"DefaultCurves": object()})
    assembly.roles = {
        "pricing": SimpleNamespace(selector=pricing_credit),
        "simulation": SimpleNamespace(selector=SimpleNamespace(objects={})),
    }
    csa = SimpleNamespace(
        inactive_netting_sets=frozenset({"n1"}), active_netting_sets=frozenset(),
        assert_unchanged=lambda: None,
    )
    with pytest.raises(ValueError, match="simulation role lacks selected counterparty credit curves"):
        resolve_exercise_credit(assembly, csa, {"n1"}, {"n1": "cp"}, ())
