"""Opt-in large five-currency native comparison and explicit scope boundaries."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import pytest

from .cases import original_sources, _matching_cells, _raw_hashes, _rows, FLOW_KEYS, FLOW_TOL, ROOT, ORACLE
from .nastier_cases import stage_nastier_book

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="large multi-currency portfolio requires a separately run native oracle")


def _run(case, *, native):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("INGOT_NATIVE_ORACLE", None)
    env.pop("PYTHONPATH", None)
    if not native:
        env["PYTHONPATH"] = str(ROOT/"src")
    command = [str(ORACLE.resolve())] if native else [sys.executable, "-m", "ingot"]
    assert not (case/"Output").exists() and not (case/"ExpectedOutput").exists()
    start = monotonic()
    result = subprocess.run(command+["Input/ore.xml"], cwd=case, env=env,
                            capture_output=True, text=True, timeout=300)
    print("native" if native else "INGOT", result.returncode, monotonic()-start)
    (case/"run.log").write_text(result.stdout + result.stderr)
    return result


def _pair(source, tmp, mode):
    settings = {"primary": {"samples": 512},
                "multiple": {"samples": 128, "multiple_netting_sets": True},
                "pairs": {"samples": 128, "alternate_ccs_pairs": True},
                "active": {"samples": 128, "active_csa": True}}[mode]
    a, trades = stage_nastier_book(source, tmp/"ingot", **settings)
    shutil.copytree(tmp/"ingot", tmp/"native")
    b = tmp/"native/Examples/Case"
    hashes = _raw_hashes(a)
    assert hashes == _raw_hashes(b)
    run = _run(a, native=False)
    native = _run(b, native=True)
    assert native.returncode == 0, native.stdout + native.stderr
    # Exit status zero alone is insufficient: these native reports are
    # required evidence, especially for active-CSA aggregation.
    assert (b/"Output/xva.csv").is_file()
    assert _raw_hashes(a) == _raw_hashes(b) == hashes
    assert len(trades) == 32
    assert {t.get("id") for t in trades} == {k[0] for k in _rows(b, "npv.csv", ("#TradeId",))}
    return a, b, run


def _deterministic(a, b, *, flow_count=1723):
    npvs, _ = _matching_cells(a, b, "npv.csv", ("#TradeId",),
                             {"NPV": 8.1e-6, "NPV(Base)": 7.1e-6})
    assert len(npvs) == 32
    assert {r["NpvCurrency"] for r in npvs.values()} == {"EUR", "USD", "GBP", "CHF", "JPY"}

    # Documented exact wrapped-coupon fixingValue diagnostic cells. The
    # native wrapper reports index->fixing(date), not effective at-par rate
    # minus spread. Exempt only the observed field/key, never coupon/amount.
    wrapped = {
        ("02", "13"): 3.377e-7,
        ("04", "13"): 3.377e-7, ("04", "16"): 5.86e-7,
        ("05", "8"): 3.927e-6, ("05", "9"): 3.49e-8,
        ("05", "19"): 2.93e-7, ("05", "21"): 3.262e-7,
        ("08", "5"): 3.54127e-5, ("08", "8"): 3.5e-8,
        ("10", "13"): 3.377e-7, ("10", "16"): 5.86e-7,
        ("10", "26"): 7.789e-7, ("10", "28"): 3.895e-7,
        ("12", "8"): 7.49e-7,
    }
    known = {(f"Funding-USD-{tid}", "1", cf): bound for (tid, cf), bound in wrapped.items()}
    aa, bb = _rows(a, "flows.csv", FLOW_KEYS), _rows(b, "flows.csv", FLOW_KEYS)
    assert aa.keys() == bb.keys() and len(aa) == flow_count
    limits = {**FLOW_TOL, "Amount": .000101, "PresentValue": 1.7e-6,
              "PresentValue(Base)": 1.5e-6, "fixingValue": 1.4e-9}
    residuals = []
    for key, row in aa.items():
        other = bb[key]
        assert row.keys() == other.keys()
        for col, val in row.items():
            if val == other[col]:
                continue
            tol = limits.get(col)
            if col == "fixingValue" and key in known and abs(float(val)-float(other[col])) > tol:
                assert row["Coupon"] == other["Coupon"] and row["Amount"] == other["Amount"]
                tol = known[key]
                residuals.append((key, abs(float(val)-float(other[col]))))
            assert tol is not None and abs(float(val)-float(other[col])) <= tol, (
                key, col, val, other[col])
    additional, _ = _matching_cells(a, b, "additional_results.csv", ("#TradeId", "ResultId"),
                                   {"ResultValue": 8e-6})
    assert len(additional) == 1004
    print("documented wrapped-coupon fixingValue deviations", residuals)
    return npvs


def _cube(case, filename, ids_to_net, dates, samples):
    ids = {tid: k for k, tid in enumerate(sorted(ids_to_net))}
    points = 1+(len(dates)-1)*samples
    out = np.full((len(ids), points), np.nan)
    with (case/"Output"/filename).open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value"]
        for row in reader:
            tid, day, sample = row["#Id"], int(row["DateIndex"]), int(row["Sample"])
            assert row["NettingSet"] == ids_to_net[tid] and row["Depth"] == "0"
            assert 0 <= day < len(dates) and row["Date"] == dates[day]
            assert (day == 0 and sample == 0) or (day > 0 and 1 <= sample <= samples)
            slot = 0 if day == 0 else 1+(day-1)*samples+sample-1
            key = ids[tid], slot
            assert np.isnan(out[key])
            out[key] = float(row["Value"])
    assert np.isfinite(out).all()
    return out


def validate_primary(a, b):
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    assert [v["requested"] for v in manifest["artifacts"] if v["name"] == "DVA"] == [False]
    npvs = _deterministic(a, b)
    xva = _rows(a, "xva.csv", ("#TradeId", "NettingSetId"))
    assert (a/"Output/xva.csv").read_bytes() == (b/"Output/xva.csv").read_bytes()
    assert len(xva) == 33 and all(r["DVA"] == "0.00" for r in xva.values())
    assert float(xva[("", "CPTY_A")]["CVA"]) == 344265.15
    gross = sum(float(r["CVA"]) for (trade, _), r in xva.items() if trade)
    assert gross == pytest.approx(3087669.67, abs=1e-6)

    net, _ = _matching_cells(a, b, "exposure_nettingset_CPTY_A.csv", ("Date",),
                              {k: .010001 for k in ("EPE", "ENE", "BaselEE", "BaselEEE",
                                  "ExpectedCollateral", "TimeWeightedBaselEPE",
                                  "TimeWeightedBaselEEPE")} | {"PFE": .030001})
    assert len(net) == 243
    dates = tuple(sorted(k[0] for k in net))
    ids = {k[0]: row["NettingSet"] for k, row in npvs.items()}
    for tid in ids:
        rows, _ = _matching_cells(a, b, f"exposure_trade_{tid}.csv", ("Date",),
            {k: 1.000001 for k in ("EPE", "ENE", "PFE", "BaselEE", "BaselEEE",
                                   "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")})
        assert len(rows) == 243
    r, ref = (_cube(c, "rawcube.csv", ids, dates, 512) for c in (a, b))
    n, nref = (_cube(c, "netcube.csv", {"CPTY_A": ""}, dates, 512) for c in (a, b))
    assert r.size == ref.size == 3964960 and n.size == nref.size == 123905
    diff = np.abs(r-ref)
    lim = np.abs(np.spacing(ref.astype(np.float32))).astype(float) + .000101
    # Sole measured sub-millieuro near-cancellation residual beyond one
    # native ULP/CSV rounding. Scope its exception to exactly this key; no
    # blanket widening for the multi-million marks.
    i = sorted(ids).index("Funding-USD-03")
    j = 1+(139-1)*512+300-1
    assert abs(float(r[i, j]-ref[i, j])) <= .000401
    lim[i, j] = .000401
    assert np.all(diff <= lim) and np.mean(diff) < .000011
    ndiff = np.abs(n-nref)
    nlim = np.abs(np.spacing(nref.astype(np.float32))).astype(float) + .000101 + diff.sum(axis=0)
    assert np.all(ndiff <= nlim) and np.mean(ndiff) < .00024
    month12 = slice(1+11*512, 1+12*512)
    positive = np.maximum(r[:, month12], 0.).sum(axis=0).mean()
    net_epe = np.maximum(r[:, month12].sum(axis=0), 0.).mean()
    assert net_epe < .1*positive
    print("keyed raw/net marks, MAE + max", r.size, n.size, diff.mean(), diff.max(),
          ndiff.mean(), ndiff.max(), "month12 gross/net", positive, net_epe)


def validate_multiple(a, b):
    """Compare every net separately, including repeated credit counterparties."""
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    npvs = _deterministic(a, b)
    xva = _rows(a, "xva.csv", ("#TradeId", "NettingSetId"))
    native = _rows(b, "xva.csv", ("#TradeId", "NettingSetId"))
    assert len(xva) == 37 and xva == native
    expected = {"CPTY_A": 106605.39, "CPTY_A_ALT": 381031.54,
                "CPTY_B": 102788.62, "CPTY_B_ALT": 23038.18, "CPTY_C": 0.}
    assert {net: float(row["CVA"]) for (trade, net), row in xva.items() if not trade} == expected
    ids = {k[0]: v["NettingSet"] for k,v in npvs.items()}
    assert set(ids.values()) == set(expected)
    for net in expected:
        name = f"exposure_nettingset_{net}.csv"
        limits = {k: .010001 for k in ("EPE", "ENE", "BaselEE", "BaselEEE",
                "ExpectedCollateral", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")} | {"PFE": .030001}
        if net == "CPTY_B_ALT":
            # In this 128-path projection, only one EPE report cell differs by
            # a second displayed cent (native net float32 rounding, 133792.86).
            # Scope the extra cent to this one measured key.
            actual, native_rows = _matching_cells(a, b, name, ("Date",),
                                                   {**limits, "EPE": .020001})
            assert all(abs(float(row["EPE"])-float(native_rows[k]["EPE"])) <= .010001
                for k, row in actual.items() if k != ("2023-10-05",))
        else:
            actual, _ = _matching_cells(a, b, name, ("Date",), limits)
        assert len(actual) == 243
        for prefix in ("cva_sensitivity_nettingset_", "colva_nettingset_"):
            assert (a/"Output"/f"{prefix}{net}.csv").read_bytes() == (b/"Output"/f"{prefix}{net}.csv").read_bytes()
    dates = tuple(sorted(k[0] for k in actual))
    for tid in ids:
        rows,_ = _matching_cells(a, b, f"exposure_trade_{tid}.csv", ("Date",),
            {k: 1.000001 for k in ("EPE", "ENE", "PFE", "BaselEE", "BaselEEE",
                                   "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")})
        assert len(rows) == 243
    r, ref = (_cube(c,"rawcube.csv",ids,dates,128) for c in (a,b))
    n, nref = (_cube(c,"netcube.csv",{net:"" for net in expected},dates,128) for c in (a,b))
    assert r.size == ref.size == 991264 and n.size == nref.size == 154885
    diff = np.abs(r-ref)
    lim = np.abs(np.spacing(ref.astype(np.float32))).astype(float) + .000101
    assert np.all(diff <= lim) and np.mean(diff) < .000012
    ndiff = np.abs(n-nref)
    raw_group_error = np.stack([diff[[i for i, t in enumerate(sorted(ids)) if ids[t]==net]].sum(axis=0)
                               for net in sorted(expected)])
    nlim = np.abs(np.spacing(nref.astype(np.float32))).astype(float)+.000101+raw_group_error
    assert np.all(ndiff <= nlim) and np.mean(ndiff) < .00024


def validate_pairs(a, b):
    """Configured non-USD funding crosses, not a reporting-currency shortcut."""
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    npvs = _deterministic(a,b,flow_count=1660)
    xva = _rows(a,"xva.csv",("#TradeId","NettingSetId"))
    assert len(xva)==33 and (a/"Output/xva.csv").read_bytes()==(b/"Output/xva.csv").read_bytes()
    assert float(xva[("","CPTY_A")]["CVA"])==751633.95
    ids={k[0]:row["NettingSet"] for k,row in npvs.items()}
    net, ref = _matching_cells(a,b,"exposure_nettingset_CPTY_A.csv",("Date",),
        {k:.010001 for k in ("EPE","ENE","BaselEE","BaselEEE","ExpectedCollateral",
        "TimeWeightedBaselEPE","TimeWeightedBaselEEPE")} | {"PFE":.500001})
    assert len(net)==243
    # Sole measured half-euro PFE difference is far below one float32 ULP
    # at its EUR60m magnitude. Do not widen the other date-specific bounds.
    assert abs(float(net[("2030-08-05",)]["PFE"])-float(ref[("2030-08-05",)]["PFE"])) <= .500001
    assert all(abs(float(row["PFE"])-float(ref[k]["PFE"])) <= .030001 for k,row in net.items()
               if k != ("2030-08-05",))
    dates=tuple(sorted(k[0] for k in net))
    for tid in ids:
        rows,_ = _matching_cells(a,b,f"exposure_trade_{tid}.csv",("Date",),
            {k:1.000001 for k in ("EPE","ENE","PFE","BaselEE","BaselEEE",
                                 "TimeWeightedBaselEPE","TimeWeightedBaselEEPE")})
        assert len(rows)==243
    raw,native=(_cube(c,"rawcube.csv",ids,dates,128) for c in (a,b))
    stored,ref=(_cube(c,"netcube.csv",{"CPTY_A":""},dates,128) for c in (a,b))
    assert raw.size==native.size==991264 and stored.size==ref.size==30977
    diff=np.abs(raw-native)
    assert np.all(diff<=np.abs(np.spacing(native.astype(np.float32))).astype(float)+.000101)
    assert np.mean(diff)<.000014
    ndiff=np.abs(stored-ref)
    assert np.all(ndiff<=np.abs(np.spacing(ref.astype(np.float32))).astype(float)+.000101+diff.sum(axis=0))
    assert np.mean(ndiff)<.00028


def validate_active_scope(a,b):
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    _deterministic(a,b)
    assert set(manifest["computed_report_files"]) == {
        "npv.csv", "additional_results.csv", "flows.csv", "cube.csv.gz",
        "scenariodata.csv.gz", "rawcube.csv", "xva_diagnostic.csv",
        "exposure_nettingset_CPTY_A_diagnostic.csv"}
    artifact, = (v for v in manifest["artifacts"] if v["name"] == "active_csa_native_xva")
    assert artifact["status"] == "UNSUPPORTED"
    for filename in ("xva.csv", "netcube.csv"):
        assert not (a/"Output"/filename).exists()
    xva = _rows(b,"xva.csv",("#TradeId","NettingSetId"))
    diag = _rows(a,"xva_diagnostic.csv",("#TradeId","NettingSetId"))
    assert len(xva) == 33 and len(diag) == 1
    native, candidate = xva[("", "CPTY_A")], diag[("", "CPTY_A")]
    for key in ("CVA", "BaselEPE", "BaselEEPE"):
        assert candidate[key] == native[key]
    assert float(native["CVA"]) == 21128.85
    rows = _rows(b,"exposure_nettingset_CPTY_A.csv",("Date",))
    actual = _rows(a,"exposure_nettingset_CPTY_A_diagnostic.csv",("Date",))
    assert rows.keys() == actual.keys() and len(rows) == 243
    assert any(float(row["ExpectedCollateral"]) != 0 for row in rows.values())
    for date_key in rows:
        for field, tol in (("EPE", .011), ("ENE", .071), ("PFE", .001), ("ExpectedCollateral", .011)):
            assert abs(float(rows[date_key][field]) - float(actual[date_key][field])) <= tol


def test_large_five_currency_native_cva(original_sources, tmp_path):
    a, b, run = _pair(original_sources, tmp_path, "primary")
    assert run.returncode == 0, run.stdout + run.stderr
    validate_primary(a, b)


def test_large_native_valid_active_csa_diagnostic(original_sources,tmp_path):
    a,b,run=_pair(original_sources,tmp_path,"active")
    assert run.returncode==255
    validate_active_scope(a,b)


def test_large_configured_pairs_native_cva(original_sources,tmp_path):
    a,b,run=_pair(original_sources,tmp_path,"pairs")
    assert run.returncode==0,run.stdout+run.stderr
    validate_pairs(a,b)


def test_large_multiple_netting_sets_native_cva(original_sources, tmp_path):
    a,b,run = _pair(original_sources,tmp_path,"multiple")
    assert run.returncode == 0, run.stdout + run.stderr
    validate_multiple(a,b)
