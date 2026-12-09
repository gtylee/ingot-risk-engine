"""Native ORE initial deterministic baseline, not native 2F XVA comparison."""
import csv
from dataclasses import replace
import os
from pathlib import Path
import subprocess
from shutil import copytree

import pytest
import QuantLib as ql

from ingot.native_gaussian_lgm2 import run_gaussian_lgm2_xva
from tests.fixtures.gaussian_lgm2_source import source_calibrated_requests
from tests.fixtures.test_source_roots import ORE_GIT_ROOT

ORACLE=Path(os.environ.get("INGOT_ORE_EXECUTABLE",
    ORE_GIT_ROOT/"build/apple-make-relwithdebinfo-arm64/App/ore"))
pytestmark=pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE")!="1",
                              reason="independent native ORE executable is opt-in")


def test_fresh_native_ore_calibrated_pillars_and_initial_market_curve_marks(tmp_path):
    pytest.importorskip("scipy")
    if not ORACLE.is_file():
        pytest.skip("native ORE executable unavailable")
    requests,_,_,_=source_calibrated_requests(tmp_path/"candidate",paths=8)
    native=tmp_path/"native"
    copytree(tmp_path/"candidate"/"Input",native/"Input")
    subprocess.run([str(ORACLE),"Input/ore.xml"],cwd=native,
                   check=True,capture_output=True,text=True)
    request=replace(requests[1],coupon_pricing="market_curve")
    _,ex,_=run_gaussian_lgm2_xva(request)
    npvs={a.trade_id:ex.raw_cube.marks.array[i,0,0] for i,a in enumerate(request.assignments)}
    with (native/"Output/npv.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert {r["#TradeId"] for r in rows}==npvs.keys()
    for row in rows:
        assert npvs[row["#TradeId"]]==pytest.approx(float(row["NPV(Base)"]),abs=5.01e-7,rel=0)
    curves={key:dict(curve.knots) for key,curve in zip(("EUR1D","EUR6M"),request.market.curves)}
    with (native/"Output/todaysmarketcalibration.csv").open() as stream:
        pillars=[r for r in csv.DictReader(stream) if r["ResultId"]=="discountFactor"
                 and r["MarketObjectId"] in curves]
    assert len(pillars)==46
    for row in pillars:
        day=ql.DateParser.parseISO(row["ResultKey1"]).to_date()
        assert curves[row["MarketObjectId"]][day]==pytest.approx(
                                  float(row["ResultValue"]),abs=5.01e-9,rel=0)
