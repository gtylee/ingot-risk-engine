from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import compile_source_cashflows
from ingot.domain import CompiledCashflow
from ingot.market import compile_cashflow_specs


FIXTURE = Path(__file__).parents[1] / "fixtures" / "minimal_eur_swap" / "Input" / "ore.xml"


def _copy_case(tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(FIXTURE.parent, case / "Input")
    return case / "Input" / "ore.xml"


def test_minimal_fixture_is_raw_only_and_enables_only_npv_cashflow():
    request = read_request(FIXTURE)
    assert request.context.asof == date(2016, 2, 5)
    assert request.context.base_currency == "EUR"
    assert request.reports == {"npv": "npv.csv", "cashflow": "flows.csv"}
    assert not (FIXTURE.parents[1] / "Output").exists()
    assert request.market_data_file.is_file()
    assert request.curve_config_file.is_file()
    assert len(request.portfolio) == 1
    assert request.portfolio[0].trade_id == "Swap_20y"


def test_market_compiles_fresh_60_period_cashflows():
    request = read_request(FIXTURE)
    flows = compile_source_cashflows(request)
    assert len(flows) == 60
    fixed, floating = [f for f in flows if f.leg_no == 0], [f for f in flows if f.leg_no == 1]
    assert len(fixed) == 20
    assert len(floating) == 40
    assert fixed[0].pay_date == date(2017, 3, 1)
    assert fixed[0].accrual_start == date(2016, 3, 1)
    assert fixed[0].accrual_end == date(2017, 3, 1)
    assert fixed[0].coupon == pytest.approx(0.021)
    assert fixed[0].discount_factor == pytest.approx(0.9787813644, abs=5e-11)
    assert floating[0].fixing_date == date(2016, 2, 26)
    assert floating[0].fixing_value == pytest.approx(0.020865, abs=1e-4)
    assert floating[-1].pay_date == date(2036, 3, 3)
    assert floating[-1].cashflow_no == 40


def test_contractual_schedule_compilation_does_not_read_market_files():
    request = replace(read_request(FIXTURE), market_data_file=Path("missing-market.txt"))
    specs = compile_cashflow_specs(request)
    assert len(specs) == 60
    assert specs[0].fixed_rate == pytest.approx(0.021)
    assert specs[0].index is None
    floating = next(spec for spec in specs if spec.leg_no == 1)
    assert floating.fixed_rate is None
    assert floating.index == "EUR-EURIBOR-6M"
    assert floating.spread == 0
    assert floating.fixing_date == date(2016, 2, 26)


def test_raw_only_multi_swap_and_fx_fixtures_parse_and_evaluate():
    fixture_root = FIXTURE.parents[2]
    multi = read_request(fixture_root / "multi_swap" / "Input" / "ore.xml")
    assert len(multi.portfolio) == 3
    assert len({trade.trade_id for trade in multi.portfolio}) == 3
    assert set(multi.reports) == {"npv"}

    fx = read_request(fixture_root / "fx_gbp_usd" / "Input" / "ore.xml")
    assert len(fx.portfolio) == 6
    evaluated = compile_source_cashflows(fx)
    assert len(evaluated) == 6
    assert all(not isinstance(flow, CompiledCashflow) for flow in evaluated)
    assert {trade.bought_currency for trade in fx.portfolio} == {"GBP", "USD"}
    assert not (fixture_root / "fx_gbp_usd" / "Output").exists()


def test_bootstrap_and_capfloor_fixtures_are_raw_only():
    fixture_root = FIXTURE.parents[2]
    for name in ("eur_ois_bootstrap", "gbp_usd_ois_bootstrap", "eur_cap_floor"):
        fixture = fixture_root / name
        assert (fixture / "Input" / "ore.xml").is_file()
        assert not (fixture / "Output").exists()
        assert not (fixture / "ExpectedOutput").exists()
    market = (fixture_root / "eur_ois_bootstrap" / "Input" / "market_20160205_flat.txt").read_text()
    assert "IR_SWAP/RATE/EUR/2D/1D/1M" in market
    assert "IR_SWAP/RATE/EUR/2D/1D/10Y" in market
    fx_market = (fixture_root / "gbp_usd_ois_bootstrap" / "Input" / "market_20160205_flat.txt").read_text()
    assert "IR_SWAP/RATE/GBP/0D/1D/10Y" in fx_market
    assert "IR_SWAP/RATE/USD/2D/1D/10Y" in fx_market
    capfloor = fixture_root / "eur_cap_floor" / "Input"
    portfolio = ET.parse(capfloor / "portfolio_swap.xml").getroot()
    assert [t.attrib["id"] for t in portfolio.findall("./Trade")] == ["EUR_CAP_3Y", "EUR_FLOOR_3Y"]
    market = (capfloor / "market_20160205_flat.txt").read_text()
    assert "CAPFLOOR/RATE_NVOL/EUR/1Y/6M/0/0/0.01" in market
    assert "CAPFLOOR/RATE_NVOL/EUR/5Y/6M/0/0/0.03" in market


def test_rejects_active_simulation_before_writing_or_parsing_market(tmp_path):
    ore_xml = _copy_case(tmp_path)
    root = ET.parse(ore_xml).getroot()
    root.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text = "Y"
    ET.ElementTree(root).write(ore_xml)
    with pytest.raises(UnsupportedInputError, match="active analytic 'simulation'"):
        read_request(ore_xml)
    assert not (ore_xml.parents[1] / "Output").exists()


def test_rejects_non_swap_trade_before_market_compilation(tmp_path):
    ore_xml = _copy_case(tmp_path)
    portfolio = ore_xml.parent / "portfolio_swap.xml"
    root = ET.parse(portfolio).getroot()
    root.find("./Trade/TradeType").text = "Swaption"
    ET.ElementTree(root).write(portfolio)
    with pytest.raises(UnsupportedInputError, match="supported types are Swap, FxForward, FxSwap and CapFloor"):
        read_request(ore_xml)


def test_nonbase_rates_trade_requires_source_fx_conversion(tmp_path):
    ore_xml = _copy_case(tmp_path)
    root = ET.parse(ore_xml).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']").text = "USD"
    ET.ElementTree(root).write(ore_xml)
    request = read_request(ore_xml)
    assert request.context.base_currency == "USD"
    with pytest.raises(UnsupportedInputError, match="no discount curve for required currency USD"):
        compile_source_cashflows(request)
