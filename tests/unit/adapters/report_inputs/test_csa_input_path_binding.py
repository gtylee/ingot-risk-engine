"""Configured CSA input paths apply consistently across calculation and reporting."""
from datetime import date
from hashlib import sha256
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs import cva_sensitivity_source
from ingot.adapters.report_inputs.exposure_linear_xva_controls import read_linear_xva_source_controls
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.scenario_inputs.exposure_exercise_credit import bind_exercise_csa_source
from ingot.errors import UnsupportedInputError


def _csa(active):
    return f"<NettingSetDefinitions><NettingSet><NettingSetId>NS</NettingSetId><ActiveCSAFlag>{str(active).lower()}</ActiveCSAFlag></NettingSet></NettingSetDefinitions>".encode()


def _layout(tmp_path, active):
    config = tmp_path / "config"
    launch = tmp_path / "launch"
    config.mkdir()
    launch.mkdir()
    intended = launch / "Input"
    intended.mkdir()
    (config / "Input").mkdir()
    (config / "Input/netting.xml").write_bytes(_csa(not active))
    (config / "netting.xml").write_bytes(_csa(not active))
    selected = intended / "netting.xml"
    selected.write_bytes(_csa(active))
    entry = config / "ore.xml"
    entry.write_text("""<ORE><Setup><Parameter name="inputPath">Input</Parameter>
      <Parameter name="outputPath">Output</Parameter></Setup><Analytics><Analytic type="xva">
      <Parameter name="active">Y</Parameter><Parameter name="baseCurrency">EUR</Parameter>
      <Parameter name="cva">Y</Parameter><Parameter name="csaFile">netting.xml</Parameter>
      <Parameter name="cvaSensi">Y</Parameter><Parameter name="cvaSensiGrid">1Y</Parameter>
      <Parameter name="exposureProfiles">Y</Parameter></Analytic></Analytics></ORE>""")
    root = ET.parse(entry).getroot()
    paths = OreRunPaths.bind(entry, root, working_directory=launch)
    portfolio = intended / "portfolio.xml"
    portfolio.write_text("""<Portfolio><Trade id="A"><Envelope><CounterParty>CP</CounterParty>
       <NettingSetId>NS</NettingSetId></Envelope></Trade></Portfolio>""")
    assembly = SimpleNamespace(entrypoint=entry, run_paths=paths, asof=date(2016, 2, 5),
                               report_request=read_ore_report_request(root),
                               source_files={"portfolioFile": portfolio},
                               assert_sources_unchanged=lambda: None)
    return entry, selected, assembly


@pytest.mark.parametrize("active", [False, True])
def test_linear_exercise_and_cva_bind_selected_not_conflicting_decoys(tmp_path, monkeypatch, active):
    entry, selected, assembly = _layout(tmp_path, active)
    expected = sha256(selected.read_bytes()).hexdigest()
    controls = read_linear_xva_source_controls(entry, paths=assembly.run_paths)
    assert controls.csa_path == selected.resolve() and controls.csa_digest == expected
    assert controls.csa_active_flags["NS"] == str(active).lower()
    # A path-only API still resolves the source's own configured Input rather
    # than the process current directory or XML neighbour.
    assert read_linear_xva_source_controls(entry).csa_active_flags["NS"] == str(not active).lower()
    csa = bind_exercise_csa_source(assembly)
    assert csa.path == selected.resolve() and csa.sha256 == expected
    assert ("NS" in csa.active_netting_sets) == active
    assert ("NS" in csa.inactive_netting_sets) != active

    class ReachedCredit(Exception):
        pass

    def reached(*args):
        raise ReachedCredit

    monkeypatch.setattr(cva_sensitivity_source, "_credit_survival_functions", reached)
    def sensitivity(digest):
        return cva_sensitivity_source.build_source_cva_sensitivity_reports(
            assembly, netting_sets=("NS",),
            profiles_by_netting_set={"NS": SimpleNamespace(dates=(assembly.asof, date(2020, 1, 1)))},
            credit_by_netting_set={"NS": object()}, discount_reference="EUR", expected_netting_sha256=digest)
    with pytest.raises(ReachedCredit):
        sensitivity(expected)
    with pytest.raises(UnsupportedInputError, match="differs from the computed exposure source"):
        sensitivity(sha256((entry.parent / "netting.xml").read_bytes()).hexdigest())

    # Missing and symlink inputs must not trigger a search beside the XML.
    selected.unlink()
    for symlink in (False, True):
        if symlink:
            selected.symlink_to(entry.parent / "netting.xml")
        with pytest.raises(UnsupportedInputError, match="configured Setup inputPath"):
            read_linear_xva_source_controls(entry, paths=assembly.run_paths)
        with pytest.raises(UnsupportedInputError, match="configured Setup inputPath"):
            bind_exercise_csa_source(assembly)
        with pytest.raises(UnsupportedInputError, match="configured Setup inputPath"):
            sensitivity(expected)
