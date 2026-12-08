"""Fresh native proof of mixed portfolio active-CSA diagnostics, not full XVA parity."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from .active_mixed_stress_cases import stage_active_mixed
from .cases import original_sources, _execute, _raw_hashes, _rows, _matching_cells, FLOW_KEYS, FLOW_TOL
from .gross_offset_cases import NETS

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="independent fresh native active-CSA stress is opt-in")


def _pair(source, root, variant, samples):
    case, trades = stage_active_mixed(source,root/"ingot",variant=variant,samples=samples)
    shutil.copytree(root/"ingot",root/"native")
    native = root/"native/Examples/Case"
    hashes = _raw_hashes(case)
    assert hashes == _raw_hashes(native)
    candidate = _execute(case)
    expected = _execute(native,native=True)
    assert expected.returncode == 0, expected.stdout+expected.stderr
    assert hashes == _raw_hashes(case) == _raw_hashes(native)
    return case,native,trades,candidate


def _native_scope(native, trades, samples):
    ids = {t.get("id") for t in trades}
    nets = {item[1] for item in NETS}
    assert set(_rows(native,"npv.csv",("#TradeId",))) == {(key,) for key in ids}
    raw = _rows(native,"rawcube.csv",("#Id","DateIndex","Sample","Depth"))
    assert len(raw) == len(ids)*(81*samples+1)
    assert {key[0] for key in raw} == ids
    xva = _rows(native,"xva.csv",("#TradeId","NettingSetId"))
    assert set(xva) == {("",net) for net in nets} | {
        (t.get("id"), t.findtext("Envelope/NettingSetId")) for t in trades}
    assert all(float(xva[("",net)]["DVA"]) == 0 for net in nets)
    profiles = {}
    collateral_activity = {}
    for i,(_,net,_,_) in enumerate(NETS):
        rows = _rows(native,f"exposure_nettingset_{net}.csv",("Date",))
        assert len(rows) == 82
        future = [abs(float(row["ExpectedCollateral"])) for row in rows.values()
                  if row["Date"] != "2016-02-05"]
        # Verify genuine future collateral activity; t0 is a legacy initial
        # report value, not evidence of any margin call.
        collateral_activity[net] = max(future)
        assert bool(max(future)) == (i < 4), (net,max(future))
        profiles[net] = rows
    return raw,xva,profiles,collateral_activity


@pytest.mark.parametrize(("variant","samples"),[
    ("swaps16",4),("linear16",4),("linear16",16),("linear16",128),
])
def test_native_active_mixed_netting_economics(original_sources,tmp_path,variant,samples):
    case,native,trades,run = _pair(original_sources,tmp_path,variant,samples)
    raw,native_xva,profiles,collateral_activity = _native_scope(native,trades,samples)
    out = case/"Output"
    receipt=json.loads((out/"ingot_original_report_manifest.json").read_text())
    assert run.returncode == 255 and receipt["error"] is None and not receipt["complete"]
    blocker=next(row for row in receipt["artifacts"] if row["name"]=="active_csa_native_xva")
    assert blocker["status"]=="UNSUPPORTED"
    assert "trade allocation" in " ".join(blocker["blockers"])
    assert not (out/"xva.csv").exists() and not (out/"netcube.csv").exists()
    assert not any(out.glob("exposure_trade_*.csv"))
    # Actual ordinary pricing and identical raw path keys before collateral.
    npv = _rows(case,"npv.csv",("#TradeId",))
    ref = _rows(native,"npv.csv",("#TradeId",))
    assert npv.keys()==ref.keys()
    for key,row in npv.items():
        for field in ("NPV","NPV(Base)"):
            assert float(row[field]) == pytest.approx(float(ref[key][field]),abs=2.1e-6,rel=0)
    flows, _ = _matching_cells(case,native,"flows.csv",FLOW_KEYS,{
        **FLOW_TOL,"Amount":.000101,"Notional":.000101,"AccruedAmount":.000101,
        "PresentValue":1e-6,"PresentValue(Base)":1e-6,"CapVolatility":1.1e-10,
        "FloorVolatility":1.1e-10,"CapStrike":1.1e-10,"FloorStrike":1.1e-10,
    })
    assert {key[0] for key in flows}=={t.get("id") for t in trades}
    actual = _rows(case,"rawcube.csv",("#Id","DateIndex","Sample","Depth"))
    assert raw.keys()==actual.keys()
    mark_error=0.
    for key,target in raw.items():
        got=actual[key]
        assert got["Date"]==target["Date"] and got["NettingSet"]==target["NettingSet"]
        want=float(target["Value"]);value=float(got["Value"])
        error=abs(want-value)
        assert error<=abs(float(np.spacing(np.float32(want))))+.000101,(key,error)
        mark_error=max(mark_error,error)
    diagnostic=_rows(case,"xva_diagnostic.csv",("#TradeId","NettingSetId"))
    assert set(diagnostic)=={("",net) for net in profiles}
    profile_error=0.
    for net,ref_rows in profiles.items():
        key=("",net)
        assert diagnostic[key]["CVA"]==native_xva[key]["CVA"]
        assert diagnostic[key]["DVA"]==diagnostic[key]["AllocatedCVA"]=="#N/A"
        actual_rows=_rows(case,f"exposure_nettingset_{net}_diagnostic.csv",("Date",))
        assert actual_rows.keys()==ref_rows.keys()
        for date_key,row in actual_rows.items():
            reference=ref_rows[date_key]
            assert row["Time"]==reference["Time"]
            for field in ("EPE","ENE","PFE","ExpectedCollateral","BaselEE","BaselEEE",
                          "TimeWeightedBaselEPE","TimeWeightedBaselEEPE"):
                delta=abs(float(row[field])-float(reference[field]))
                assert delta<=.010001,(net,date_key,field,delta)
                profile_error=max(profile_error,delta)
    print(f"{variant}/{samples}: {len(raw)} raw marks max {mark_error:g}, "
          f"{sum(map(len,profiles.values()))} profile dates max {profile_error:g}; "
          f"native net CVA exact cents; future collateral maxima {collateral_activity}")


def test_native_mixed_exercise_stretch_is_not_claimed_by_linear_route(original_sources,tmp_path):
    case,native,trades,run = _pair(original_sources,tmp_path,"exercise32",4)
    _native_scope(native,trades,4)
    # Native prices the entire exercise + linear book. INGOT does not yet
    # compose its separate exercise lane onto the active mixed-product path
    # cube. Do not interpret a partial ordinary or standalone exercise
    # calculation as a complete XVA result for these agreements.
    assert run.returncode == 255, run.stdout+run.stderr
    assert "cannot safely plan unrepresented active npv parameters" in run.stdout+run.stderr
    assert not (case/"Output/xva.csv").exists()
    assert not (case/"Output/rawcube.csv").exists()
