"""Fresh larger source portfolio and explicit mixed-CCS route scope checks."""
from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np
import pytest

from .cases import original_sources, _execute, _matching_cells, _raw_hashes, _rows, FLOW_KEYS, FLOW_TOL
from .tough_cases import stage_tough_book

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="larger multi-currency book requires a fresh separate native oracle")
SAMPLES, DATES = 256, 243
CUBE_POINTS = (DATES-1)*SAMPLES + 1


def _paired_book(source, root, **settings):
    a, trades = stage_tough_book(source, root/"ingot", samples=SAMPLES, **settings)
    shutil.copytree(root/"ingot", root/"native")
    b = root/"native/Examples/Case"
    hashes = _raw_hashes(a)
    assert hashes == _raw_hashes(b)
    run = _execute(a)
    # Only now execute the separate native oracle. Its outputs are never
    # accessible to the candidate through source or report selection.
    native = _execute(b, native=True)
    assert native.returncode == 0, native.stdout + native.stderr
    assert _raw_hashes(a) == _raw_hashes(b) == hashes
    trade_ids = {t.get("id") for t in trades}
    assert len(trade_ids) == 15
    assert {r[0] for r in _rows(b, "npv.csv", ("#TradeId",))} == trade_ids
    return a, b, run, trades


def _deterministic(a, b, *, reset_count):
    # Six-decimal NPV output exhibits a few micro-unit differences on
    # multi-million principal exchanges; require strict keyed row coverage.
    rows, native = _matching_cells(a, b, "npv.csv", ("#TradeId",), {
        "NPV": 2.1e-6, "NPV(Base)": 2.1e-6,
    })
    assert len(rows) == len(native) == 15

    # A known distinct diagnostic field difference: the native FX-linked
    # coupon fixingValue is the full index forecast rather than the effective
    # at-par coupon rate minus spread. Never permit this difference in actual
    # Coupon/Amount/PV values or other trades. This is independently reported
    # as a residual, not used to claim exact cashflow-field parity.
    aa, bb = _rows(a, "flows.csv", FLOW_KEYS), _rows(b, "flows.csv", FLOW_KEYS)
    assert aa.keys() == bb.keys()
    assert len(aa) == (454 if reset_count == 2 else 444)
    diagnostic_differences = []
    known_wrapped_coupon_fields = {
        ("Funding-USD-02", "1", "13"): 3.377e-7,
        ("Funding-USD-02", "1", "16"): 5.86e-7,
    }
    tolerances = {**FLOW_TOL, "Amount": .000101, "PresentValue": 8e-7,
                  "PresentValue(Base)": 8e-7, "fixingValue": 1.4e-9}
    for key, row in aa.items():
        other = bb[key]
        assert row.keys() == other.keys()
        for col, value in row.items():
            if value == other[col]:
                continue
            limit = tolerances.get(col)
            if col == "fixingValue" and key in known_wrapped_coupon_fields:
                if abs(float(value)-float(other[col])) > limit:
                    assert row["Coupon"] == other["Coupon"]
                    assert row["Amount"] == other["Amount"]
                    diagnostic_differences.append((key, abs(float(value)-float(other[col]))))
                    limit = known_wrapped_coupon_fields[key]
            assert limit is not None and abs(float(value)-float(other[col])) <= limit, (
                key, col, value, other[col], limit)
    print("FX-linked diagnostic fixingValue residuals", diagnostic_differences)


def _cube(case, filename, ids_to_net, dates):
    # Dense keyed rows are small (~7.5 MB); no dependence on report sort
    # order, no approximate key matching, and no memory-heavy million dicts.
    ids = {tid: pos for pos, tid in enumerate(sorted(ids_to_net))}
    buffer = np.full((len(ids), CUBE_POINTS), np.nan)
    with (case/"Output"/filename).open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["#Id", "NettingSet", "DateIndex", "Date", "Sample", "Depth", "Value"]
        for row in reader:
            tid, d, sample = row["#Id"], int(row["DateIndex"]), int(row["Sample"])
            assert row["NettingSet"] == ids_to_net[tid]
            assert row["Depth"] == "0" and 0 <= d < DATES
            assert row["Date"] == dates[d]
            if d == 0:
                assert sample == 0
                slot = 0
            else:
                assert 1 <= sample <= SAMPLES
                slot = 1+(d-1)*SAMPLES+sample-1
            key = ids[tid], slot
            assert np.isnan(buffer[key]), (filename, tid, d, sample)
            buffer[key] = float(row["Value"])
    assert np.isfinite(buffer).all(), "missing or invalid native cube coordinate"
    return buffer


def _cube_parity(actual, native, *, constituent_error=0.0):
    assert actual.shape == native.shape
    error = np.abs(actual-native)
    # FloatNPVCube stores float32 marks and serializes at 4 decimals; one
    # native-float ULP at the observed magnitude plus CSV rounding.
    # Netting can combine offsetting large marks; bound any constituent
    # serialization error before the final net float32 rounding too.
    limit = (np.abs(np.spacing(native.astype(np.float32))).astype(float)
             + .000101 + constituent_error)
    assert np.all(error <= limit), float(np.max(error-limit))
    assert np.mean(error) < .00002
    print(f"{actual.size:,} keyed marks: MAE {np.mean(error):.9g}, max {np.max(error):.9g}")


def _gross_netting_evidence(raw, net):
    positive = np.maximum(raw, 0.).sum(axis=0)
    negative = np.maximum(-raw, 0.).sum(axis=0)
    aggregate = raw.sum(axis=0)
    # The native net cube is float32-rounded after aggregating the per-trade
    # deflated marks, not an independently simulated trajectory.
    max_ulp = np.abs(np.spacing(net.astype(np.float32))).astype(float)
    assert np.all(np.abs(aggregate-net) <= max_ulp + raw.shape[0]*.0001)
    assert np.all(positive >= np.maximum(aggregate, 0.))
    assert np.all(negative >= np.maximum(-aggregate, 0.))
    one_year = slice(1+11*SAMPLES, 1+12*SAMPLES)
    gross_epe = float(np.mean(positive[one_year]))
    net_epe = float(np.mean(np.maximum(aggregate[one_year], 0.)))
    assert net_epe < .6*gross_epe
    print(f"Month 12 deflated gross EPE {gross_epe:,.2f}, net {net_epe:,.2f}")


@pytest.mark.parametrize("shared_resets", (False, True))
def test_tough_15_trade_four_currency_book(original_sources, tmp_path, shared_resets):
    a, b, run, trades = _paired_book(original_sources, tmp_path, shared_distinct_resets=shared_resets)
    assert run.returncode == 0, run.stdout + run.stderr
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is True
    assert [v["requested"] for v in manifest["artifacts"] if v["name"] == "DVA"] == [False]
    _deterministic(a, b, reset_count=2 if shared_resets else 1)
    xva = _rows(a, "xva.csv", ("#TradeId", "NettingSetId"))
    assert xva == _rows(b, "xva.csv", ("#TradeId", "NettingSetId")) and len(xva) == 16
    assert (a/"Output/xva.csv").read_bytes() == (b/"Output/xva.csv").read_bytes()
    assert all(row["DVA"] == "0.00" for row in xva.values()), "DVA was not requested"
    net_cva = float(xva[("", "CPTY_A")]["CVA"])
    gross_cva = sum(float(row["CVA"]) for (trade, _net), row in xva.items() if trade)
    assert net_cva == (86249.24 if shared_resets else 81163.64)
    assert gross_cva == pytest.approx(234730.77 if shared_resets else 240987.77, abs=1e-6)
    assert net_cva < .4*gross_cva
    print(f"EUR net CVA {net_cva:,.2f}, standalone sum {gross_cva:,.2f}")

    exposure_fields = ("EPE", "ENE", "PFE", "ExpectedCollateral",
                       "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE")
    net_rows, _ = _matching_cells(a, b, "exposure_nettingset_CPTY_A.csv", ("Date",),
                                  {k: .010001 for k in exposure_fields})
    assert len(net_rows) == DATES
    dates = tuple(sorted(key[0] for key in net_rows))

    bindings = {t.get("id"): t.findtext("Envelope/NettingSetId") for t in trades}
    for tid in bindings:
        rows, _ = _matching_cells(a, b, f"exposure_trade_{tid}.csv", ("Date",),
                                  {k: 1.000001 for k in exposure_fields})
        assert len(rows) == DATES
    raw, native_raw = (_cube(c, "rawcube.csv", bindings, dates) for c in (a, b))
    net, native_net = (_cube(c, "netcube.csv", {"CPTY_A": ""}, dates) for c in (a, b))
    assert raw.size == native_raw.size == 929295
    assert net.size == native_net.size == 61953
    _cube_parity(raw, native_raw)
    _cube_parity(net, native_net, constituent_error=np.abs(raw-native_raw).sum(axis=0))
    _gross_netting_evidence(raw, net[0])


def test_three_netting_set_mixed_swap_request_records_explicit_scope_failure(original_sources, tmp_path):
    # Valid native request, not passed off as candidate XVA or silently
    # regrouped into one counterparty. Deterministic outputs remain valid.
    a, b, run, trades = _paired_book(original_sources, tmp_path, multiple_netting_sets=True)
    assert run.returncode == 255
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert set(manifest["computed_report_files"]) == {"npv.csv", "flows.csv", "additional_results.csv"}
    for name in ("simulation", "xva"):
        artifact, = (v for v in manifest["artifacts"] if v["name"] == name)
        assert artifact["status"] == "UNSUPPORTED"
        assert artifact["blockers"] == ["CCS XVA route requires one source netting set and counterparty"]
    for filename in ("xva.csv", "rawcube.csv", "netcube.csv", "cube.csv.gz"):
        assert not (a/"Output"/filename).exists()
    _deterministic(a, b, reset_count=1)
    xva = _rows(b, "xva.csv", ("#TradeId", "NettingSetId"))
    assert len(xva) == 18
    ids = {t.get("id"): t.findtext("Envelope/NettingSetId") for t in trades}
    assert set(ids.values()) == {"CPTY_A", "CPTY_B", "CPTY_C"}
    for net_id in sorted(set(ids.values())):
        rows = _rows(b, f"exposure_nettingset_{net_id}.csv", ("Date",))
        assert len(rows) == DATES
        gross = sum(float(row["CVA"]) for (trade, net), row in xva.items()
                    if trade and net == net_id)
        net_cva = float(xva[("", net_id)]["CVA"])
        assert 0 <= net_cva <= gross
        print("native-only netting", net_id, net_cva, gross)
    dates = tuple(sorted(k[0] for k in rows))
    assert _cube(b, "rawcube.csv", ids, dates).size == 929295
    assert _cube(b, "netcube.csv", {net: "" for net in ids.values()}, dates).size == 185859


def test_non_eur_usd_cross_currency_swap_scope_is_explicit(original_sources, tmp_path):
    # Same four-ccy economic composition but different funding pairs.
    a, b, run, trades = _paired_book(original_sources, tmp_path, include_non_usd_ccs=True)
    assert run.returncode == 255
    manifest = json.loads((a/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["complete"] is False
    assert manifest["error"] == "source CCS valuation failed: bounded CCS pricing supports EUR/USD contracts only"
    assert not manifest["computed_report_files"]
    assert not (a/"Output/npv.csv").exists()
    xva = _rows(b, "xva.csv", ("#TradeId", "NettingSetId"))
    assert len(xva) == 16 and ("", "CPTY_A") in xva
    assert all((t.get("id"), "CPTY_A") in xva for t in trades)
