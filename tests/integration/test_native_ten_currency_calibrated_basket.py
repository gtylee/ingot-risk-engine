"""Fresh ORE initial values for the overlapping 29 raw source trades.

The additionally constructed OIS and CCS do not belong to the source XML.
The native LGM path clock and exact events are not ORE's simulation grid.
"""
import csv
import os
from pathlib import Path
from shutil import copytree
import subprocess

import pytest

from ingot.native_ccs_scenarios import run_native_ccs_composition
from examples.native_ten_currency_calibrated_book import SOURCE, calibrated_book
from tests.fixtures.test_source_roots import ORE_GIT_ROOT

ORACLE=Path(os.environ.get("INGOT_ORE_EXECUTABLE",
    ORE_GIT_ROOT/"build/apple-make-relwithdebinfo-arm64/App/ore"))
pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
                              reason="independent native ORE executable is opt-in")


def test_original_term_swaps_and_settlement_adjusted_fx_t0_marks_match_fresh_ore(tmp_path):
    if not ORACLE.is_file():
        pytest.skip("native ORE executable unavailable")
    source=tmp_path/"candidate"/"Input"
    oracle=tmp_path/"native"
    copytree(SOURCE,source)
    copytree(SOURCE,oracle/"Input")
    comp=calibrated_book(paths=4,source=source)
    _,exposure,_=run_native_ccs_composition(comp)
    marks={a.trade_id:exposure.raw_cube.marks.array[i,0,0]
           for i,a in enumerate(comp.assignments)}
    subprocess.run([str(ORACLE),"Input/ore.xml"],cwd=oracle,
                   check=True,capture_output=True,text=True)
    with (oracle/"Output/npv.csv").open() as stream:
        results=list(csv.DictReader(stream))
    assert len(results)==29
    assert all(row["BaseCurrency"]=="CAD" for row in results)
    original={a.trade_id for a in comp.assignments if a.trade_id.startswith(("IRS-","FX-"))}
    assert original=={row["#TradeId"] for row in results}
    for row in results:
        assert marks[row["#TradeId"]]==pytest.approx(float(row["NPV(Base)"]),abs=5.01e-7,rel=0)
