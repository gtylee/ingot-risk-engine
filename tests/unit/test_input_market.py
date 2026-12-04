from __future__ import annotations

from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import UnsupportedInputError, read_request
from ingot.market import compile_cashflows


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
    flows = compile_cashflows(request)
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
    with pytest.raises(UnsupportedInputError, match="supported types are Swap and FxForward"):
        read_request(ore_xml)


def test_rejects_unsupported_base_currency(tmp_path):
    ore_xml = _copy_case(tmp_path)
    root = ET.parse(ore_xml).getroot()
    root.find("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']").text = "USD"
    ET.ElementTree(root).write(ore_xml)
    with pytest.raises(UnsupportedInputError, match="only supports EUR base currency"):
        read_request(ore_xml)
