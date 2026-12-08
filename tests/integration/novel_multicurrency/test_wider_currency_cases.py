"""Native-backed expansion evidence: positive six and modern fourteen scope."""
from __future__ import annotations

from io import BytesIO
from math import isfinite
import os
import shutil
import subprocess
import tarfile

import pytest

from .cases import (
    FLOW_KEYS, FLOW_TOL, ORACLE, PIN, SOURCE, _execute, _matching_cells,
    _raw_hashes, _rows, original_sources,
)
from .wider_currency_cases import RATES, stage_old_six_currency_book, stage_products_book

pytestmark = pytest.mark.skipif(
    os.environ.get("INGOT_NATIVE_ORACLE") != "1",
    reason="currency expansion requires fresh separate native ORE verification",
)


@pytest.fixture(scope="module")
def products_source(tmp_path_factory):
    if not ORACLE.is_file():
        pytest.skip("native ORE executable unavailable")
    if subprocess.run(["git", "-C", str(SOURCE), "cat-file", "-e", f"{PIN}^{{commit}}"],
                      capture_output=True).returncode:
        pytest.skip("pinned ORE source unavailable")
    raw = subprocess.check_output(["git", "-C", str(SOURCE), "archive", PIN,
                                   "Examples/Products/Input"])
    root = tmp_path_factory.mktemp("products-raw-inputs")
    with tarfile.open(fileobj=BytesIO(raw)) as archive:
        archive.extractall(root, filter="data")
    return root/"Examples/Products/Input"


def _fresh_pair(stage, source, root, **settings):
    a, trades = stage(source, root/"ingot", **settings)
    shutil.copytree(root/"ingot", root/"native")
    b = root/"native/Examples/Case"
    hashes = _raw_hashes(a)
    assert hashes == _raw_hashes(b)
    run = _execute(a)
    native = _execute(b, native=True)
    assert native.returncode == 0, native.stdout + native.stderr
    native_npvs = _rows(b, "npv.csv", ("#TradeId",))
    assert native_npvs.keys() == {(t.get("id"),) for t in trades}
    assert all(isfinite(float(row["NPV(Base)"])) for row in native_npvs.values())
    assert _raw_hashes(a) == _raw_hashes(b) == hashes
    return a, b, run, native_npvs


def _compare_npvs(a, b, count):
    actual, expected = _matching_cells(a,b,"npv.csv",("#TradeId",),{
        "NPV": 7.1e-7, "NPV(Base)": 5.1e-7, "MaturityTime": 5.1e-7,
        "Notional": .005001, "Notional(Base)": .005001,
    })
    assert len(actual) == len(expected) == count
    return actual


def _compare_flows(a, b, count, *, base_pv_tolerance=1.1e-9):
    actual, expected = _matching_cells(a,b,"flows.csv",FLOW_KEYS,{
        **FLOW_TOL, "Amount": .000101, "PresentValue": 6.0e-8, "PresentValue(Base)": base_pv_tolerance,
    })
    assert len(actual) == len(expected) == count


def test_six_currency_source_rates(original_sources,tmp_path):
    a,b,run,_ = _fresh_pair(stage_old_six_currency_book,original_sources,tmp_path,
                             mode="rates",explicit_sek_fx=True)
    assert run.returncode==0,run.stdout+run.stderr
    npvs = _compare_npvs(a,b,12)
    assert {row["NpvCurrency"] for row in npvs.values()} == {"EUR","GBP","USD","CHF","JPY","SEK"}
    _compare_flows(a,b,272)
    # Native source missing an explicit EUR/SEK index uses exactly the
    # convention encoded in this alternate source fixture.
    default,_ = stage_old_six_currency_book(original_sources,tmp_path/"native-default",
                                             mode="rates")
    native = _execute(default,native=True)
    assert native.returncode==0,native.stdout+native.stderr
    for name in ("npv.csv","flows.csv"):
        assert (b/"Output"/name).read_bytes()==(default/"Output"/name).read_bytes()


def test_six_currency_source_forwards(original_sources,tmp_path):
    a,b,run,_ = _fresh_pair(stage_old_six_currency_book,original_sources,tmp_path,
                             mode="fx",explicit_sek_fx=True)
    assert run.returncode==0,run.stdout+run.stderr
    rows = _compare_npvs(a,b,5)
    # Economic-leg selection, not lexical minimum, is exercised by JPY
    # and SEK. Native printed amounts and base conversions must match.
    for ccy in ("JPY","SEK"):
        assert rows[(f"Old-FX-EUR-{ccy}",)]["NotionalCurrency"] == ccy


def test_source_empty_single_curve_discount(original_sources,tmp_path):
    a,b,run,_ = _fresh_pair(stage_old_six_currency_book,original_sources,tmp_path/"empty",
                             mode="rates",only_sek=True)
    assert run.returncode==0,run.stdout+run.stderr
    _compare_npvs(a,b,2)
    # Native explicitly self-discounting is equivalent to native empty
    # DiscountCurve; compare the independent source variant byte-for-byte.
    explicit,_ = stage_old_six_currency_book(original_sources,tmp_path/"explicit",
                          mode="rates",only_sek=True,explicit_self_discount=True)
    native = _execute(explicit,native=True)
    assert native.returncode==0,native.stdout+native.stderr
    for name in ("npv.csv","flows.csv"):
        assert (b/"Output"/name).read_bytes()==(explicit/"Output"/name).read_bytes()
    _compare_flows(a,b,36,base_pv_tolerance=5e-9)


def test_modern_fourteen_currency_native_scope(products_source,tmp_path):
    a,b,run,npvs = _fresh_pair(stage_products_book,products_source,tmp_path)
    # 14 rates and 13 physical FX forwards, native genuinely priced every
    # contract. The modern market input contains additional native roles
    # and helper families not yet represented by the ordinary INGOT route.
    assert len(npvs)==27
    assert {r["NpvCurrency"] for key,r in npvs.items() if key[0].startswith("Rates-")} == set(RATES)
    assert len(_rows(b,"flows.csv",FLOW_KEYS))==352
    assert sum(float(r["NPV(Base)"]) for r in npvs.values()) == pytest.approx(190592.754062,abs=1e-6)
    assert run.returncode==255
    assert "cannot safely plan unrepresented active npv parameters" in run.stdout+run.stderr
    assert not (a/"Output"/"npv.csv").exists()


def test_modern_narrow_source_exposes_original_curve_recipe_gap(products_source,tmp_path):
    # Restrict to one EUR/USD physical forward, keep the configured rates
    # and actual market quotes, remove irrelevant analytical roles/output.
    # The native scope still prices exactly the requested forward.
    a,b,run,npvs = _fresh_pair(stage_products_book,products_source,tmp_path,
        mode="fx",currencies={"EUR","USD"},normalize_csv=True,
        request_additional=False,narrow_linear=True)
    assert len(npvs)==1
    assert run.returncode==255
    assert "selected curve 'EUR-EONIA' segment needs explicit type and convention reference" in run.stdout+run.stderr
    assert not (a/"Output"/"npv.csv").exists()
