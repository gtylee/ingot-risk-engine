"""Native raw FX states prove traded spot and reporting spot are independent."""
from __future__ import annotations

from tests.fixtures.test_source_roots import ORE_GIT_ROOT

import csv
from datetime import date
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from ingot.adapters.scenario_inputs.raw_fx import price_raw_gbpusd_forward_scenarios

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_EXEC = Path(os.environ.get("INGOT_ORE_EXECUTABLE", str(
    ORE_GIT_ROOT / 'build/apple-make-relwithdebinfo-arm64/App/ORE')))


def _native_raw(case: Path, fixture: str, *, shock=False):
    shutil.copytree(_FIXTURES / fixture / "Input", case / "Input")
    if shock:
        file = case / "Input/market_20160205_flat.txt"
        source = file.read_text()
        assert source.count("20160205 FX/RATE/EUR/GBP 0.75") == 1
        file.write_text(source.replace("20160205 FX/RATE/EUR/GBP 0.75",
                                       "20160205 FX/RATE/EUR/GBP 0.7575"))
    subprocess.run([str(_EXEC), "Input/ore.xml"], cwd=case, check=True,
                   capture_output=True, text=True, timeout=120)
    with (case/"Output/npv.csv").open() as stream:
        return next(row for row in csv.DictReader(stream)
                    if row["#TradeId"] == "FX_GBP_USD_1Y")


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not _EXEC.is_file(),
                    reason="opt-in fresh raw native FX oracle")
def test_native_traded_cross_remains_unchanged_under_reporting_only_stress(tmp_path):
    base = _native_raw(tmp_path/"base", "fx_gbp_usd")
    stressed = _native_raw(tmp_path/"stressed", "fx_gbp_usd", shock=True)
    assert base["NPV"] == stressed["NPV"] == "36.929287"
    assert base["NPV(Base)"] == stressed["NPV(Base)"] == "35.172659"
    assert base["Notional(Base)"] != stressed["Notional(Base)"]


@pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1" or not _EXEC.is_file(),
                    reason="opt-in fresh raw native FX oracle")
def test_native_direct_traded_spot_matches_seeded_path_t0(tmp_path):
    native = _native_raw(tmp_path/"native", "gbp_usd_ois_bootstrap")
    ingot = price_raw_gbpusd_forward_scenarios(
        _FIXTURES/"gbp_usd_ois_bootstrap/Input/ore.xml",
        trade_id="FX_GBP_USD_1Y", observation_dates=(date(2016,8,5),),
        path_count=1, seed=5, run_id="native-direct-spot-t0",
        fx_volatility_assumption=0.)
    assert ingot.spot_quote_ids == ("FX/RATE/GBP/USD",)
    assert ingot.npv_t0_usd == pytest.approx(float(native["NPV"]), abs=5.1e-7)
    assert ingot.npv_t0_usd*ingot.evaluated.sold_fx_to_base == pytest.approx(
        float(native["NPV(Base)"]), abs=5.1e-7)
