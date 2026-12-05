import csv
import json
from pathlib import Path

from ingot.cli import main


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


def test_ordinary_cli_remains_closed_and_compatibility_flags_are_required(tmp_path):
    assert main([str(NATIVE/'ore.xml')])==2
    assert main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility'])==2
    assert main([str(NATIVE/'ore.xml'),'--diagnostic-output',str(tmp_path)])==2
    assert not list(tmp_path.iterdir())
