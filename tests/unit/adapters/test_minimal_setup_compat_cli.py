import csv
import json
from pathlib import Path

from ingot.cli import main
from ingot.adapters import minimal_setup_compat_cli as compat_cli


NATIVE=Path('/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input')
PINNED=Path('/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input')


def test_explicit_original_1000_path_cli_writes_labelled_computed_reports(tmp_path):
    output=tmp_path/'diagnostics'
    status=main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility',
                 '--pinned-input',str(PINNED),'--diagnostic-output',str(output)])
    assert status==0
    assert {p.name for p in output.iterdir()}=={
        'npv.csv','flows.csv','curves.csv','ingot_compatibility_cube.csv',
        'ingot_compatibility_exposure.csv','ingot_compatibility_manifest.json'}
    manifest=json.loads((output/'ingot_compatibility_manifest.json').read_text())
    assert manifest['path_count']==1000
    assert manifest['observation_count']==81
    assert manifest['process_clock']=='ACT/ACT-ISDA'
    assert manifest['source_curve_clock']=='ACT/360'
    assert manifest['cube_unit']=='EUR/numeraire'
    assert manifest['native_ore_executable_run'] is False
    assert [x[0] for x in manifest['blocked_analytics']]==['simulation','xva']
    with (output/'ingot_compatibility_cube.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==81001
    assert rows[0]['Sample']=='0' and rows[0]['Date']=='2016-02-05'
    assert rows[1]['Sample']=='1' and rows[1]['Date']=='2016-08-05'
    assert rows[-1]['Sample']=='1000' and rows[-1]['Date']=='2056-08-07'
    assert all(row['ValueUnit']=='EUR/numeraire' for row in rows[:10])
    with (output/'ingot_compatibility_exposure.csv').open() as stream:
        profiles=list(csv.DictReader(stream))
    assert len(profiles)==82
    assert profiles[0]['Date']=='2016-02-05'


def test_one_argument_original_cli_routes_to_scoped_diagnostic_then_fails_full_gate(monkeypatch):
    calls=[]
    monkeypatch.setattr(compat_cli,"is_original_minimal_setup_ore",lambda path: True)
    monkeypatch.setattr(compat_cli,"run_original_minimal_setup_cli",
                        lambda path: calls.append(path) or {
                            "blocked_analytics":(("simulation","scope"),("xva","scope")),
                            "unavailable_report_details":(("curves:today_market_calibration","scope"),)})
    assert main([str(NATIVE/'ore.xml')])==2
    assert calls==[NATIVE/'ore.xml']


def test_ordinary_cli_rejects_incomplete_compatibility_flags(tmp_path):
    assert main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility'])==2
    assert main([str(NATIVE/'ore.xml'),'--diagnostic-output',str(tmp_path)])==2
    assert not list(tmp_path.iterdir())


def test_packaged_selector_view_uses_only_source_files_and_exact_selector_transform():
    with compat_cli._packaged_default_selector_view(NATIVE) as companion:
        assert (companion/'ore.xml').read_bytes()==(
            NATIVE/'ore.xml').read_bytes().replace(b'>libor</Parameter>',b'>default</Parameter>')
        assert all((companion/name).read_bytes()==(NATIVE/name).read_bytes()
                   for name in compat_cli._SOURCE_FILES if name!='ore.xml')


def test_packaged_selector_view_rejects_changed_raw_ore(tmp_path):
    changed=tmp_path/'Input'
    changed.mkdir()
    (changed/'ore.xml').write_bytes((NATIVE/'ore.xml').read_bytes().replace(b'libor',b'other'))
    try:
        with compat_cli._packaged_default_selector_view(changed):
            raise AssertionError("changed source unexpectedly accepted")
    except ValueError as exc:
        assert "unchanged packaged MinimalSetup ore.xml" in str(exc)
