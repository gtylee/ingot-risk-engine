"""Raw-input ordinary equity report proof against the pinned native mixed book."""
from csv import DictReader
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
from types import MappingProxyType
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_xml import _date_ore
from ingot.adapters.report_inputs.equity_linear_market import read_equity_linear_market
from ingot.adapters.report_inputs.equity_linear_source import EquityLinearSource, _portfolio
from ingot.adapters.report_inputs.exposure_equity_ordinary import price_exposure_equity_ordinary
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowNumberFormat, render_ore_cashflow_report
from ingot.reports.ore_npv import OreNpvNumberFormat, render_ore_npv_report


_TESTS = Path(__file__).resolve().parents[3]
_FIXTURE = _TESTS / "fixtures" / "ore_equity_mixed_xva"
_ORACLE = _TESTS / "oracle_records" / "equity_mixed_xva"


def _selected_market(case):
    """Test-only projection of the exact mixed raw portfolio and pricing roles."""
    inputs = case / "Input"
    names = {
        "entrypoint": "ore.xml", "marketConfigFile": "todaysmarket.xml",
        "portfolioFile": "portfolio.xml", "marketDataFile": "marketdata.txt",
        "conventionsFile": "conventions.xml", "curveConfigFile": "curveconfig.xml",
        "fixingDataFile": "fixings.txt", "pricingEnginesFile": "pricingengine.xml",
        "simulation": "simulation.xml",
    }
    files = {key: bind_source_file(inputs / name, key) for key, name in names.items()}
    root = ET.fromstring(files["entrypoint"].contents)
    asof = _date_ore(root.findtext("./Setup/Parameter[@name='asofDate']"), "equity example")
    base_currency = root.findtext("./Analytics/Analytic[@type='npv']/Parameter[@name='baseCurrency']")
    full_portfolio = ET.fromstring(files["portfolioFile"].contents)
    selected = ET.Element("Portfolio")
    selected.extend(trade for trade in full_portfolio
                    if trade.findtext("TradeType") in {"EquityForward", "EquityOption"})
    currency = selected[0].findtext("./EquityForwardData/Currency")
    trades = _portfolio(selected, asof, currency)
    provenance = sha256("".join(file.sha256 for file in files.values()).encode()).hexdigest()
    source = EquityLinearSource(root, MappingProxyType(files), asof, currency,
        trades[0].contract.underlying_id, trades, MappingProxyType({}), (), 0.0, provenance)
    market = read_equity_linear_market(source)

    pricing = resolve_market_roles(root, files["marketConfigFile"].path)["pricing"]
    pair = base_currency + currency
    spot_ref = pricing.objects["FxSpots"].values[pair]
    spot_id = "FX/RATE/" + spot_ref.removeprefix("FX/")
    spot, duplicates = read_ore_market_quotes(files["marketDataFile"].path, asof, {spot_id})
    assert not duplicates
    return market, base_currency, {currency: 1.0 / spot[spot_id]}


def _equity_rows(contents):
    return tuple(row for row in DictReader(StringIO(contents))
                 if row.get("Type", row.get("TradeType")) in {"EquityForward", "EquityOption"})


@pytest.mark.parametrize("case_name", ["plus", "minus"])
def test_complete_equity_rows_match_pinned_native_reporting(case_name, tmp_path):
    manifest = json.loads((_ORACLE / "manifest.json").read_text())
    for name, expected in manifest["inputs"].items():
        assert sha256((_FIXTURE / name).read_bytes()).hexdigest() == expected

    case = _FIXTURE
    if case_name == "minus":
        case = tmp_path / "minus"
        shutil.copytree(_FIXTURE, case)
        shutil.copyfile(_FIXTURE / "minus" / "simulation.xml", case / "Input" / "simulation.xml")
    market, base, rates = _selected_market(case)
    report = price_exposure_equity_ordinary(market, base_currency=base, fx_to_base=rates)
    npv = render_ore_npv_report(report.npv, number_format=OreNpvNumberFormat.SOURCE_FIXED)
    flows = render_ore_cashflow_report(report.cashflows, number_format=OreCashflowNumberFormat.SOURCE_FIXED)
    for filename, actual in (("npv.csv", npv), ("flows.csv", flows)):
        oracle = (_ORACLE / case_name / filename).read_bytes()
        assert sha256(oracle).hexdigest() == manifest["record_sha256"][f"{case_name}/{filename}"]
        assert _equity_rows(actual) == _equity_rows(oracle.decode())
    assert [r.trade_type for r in report.npv] == ["EquityOption", "EquityForward"]
    assert [(r.flow_type, r.cashflow_no, r.leg_no) for r in report.cashflows] == [
        ("ExpectedFlow", 1, 0), ("Premium", 1, 0),
    ]
    assert report.cashflows[1].amount == -123.45
    assert all(r.currency == "USD" and r.base_currency == "EUR" for r in report.cashflows)
    assert all(r.notional_currency == "USD" and r.npv_currency == "USD"
               and r.base_currency == "EUR" for r in report.npv)
    assert market.pay_curve.curve_id != market.forecast_curve.curve_id


def test_equity_fx_requires_explicit_positive_oriented_conversion():
    market, base, rates = _selected_market(_FIXTURE)
    for malformed in ({}, {"EUR": 1.0}, {"USD": 0.0}, {"USD": True}, {"USD": float("inf")},
                      {"USD": rates["USD"], "EUR": 0.9}, {"USDEUR": rates["USD"]}):
        with pytest.raises(UnsupportedInputError, match="FX|conversion"):
            price_exposure_equity_ordinary(market, base_currency=base, fx_to_base=malformed)
    same = price_exposure_equity_ordinary(market, base_currency=market.source.currency, fx_to_base={})
    assert all(row.npv_local == row.npv_base for row in same.npv)
    assert all(row.present_value == row.present_value_base for row in same.cashflows)


def test_equity_rows_reject_source_mutation_and_role_loss(tmp_path):
    case = tmp_path / "case"
    shutil.copytree(_FIXTURE, case)
    market, base, rates = _selected_market(case)
    with pytest.raises(UnsupportedInputError, match="independent curve roles"):
        price_exposure_equity_ordinary(replace(market, forecast_curve=market.pay_curve),
                                       base_currency=base, fx_to_base=rates)
    source = case / "Input" / "marketdata.txt"
    source.write_text(source.read_text().replace(" 101.5", " 102.5"))
    with pytest.raises(UnsupportedInputError, match="raw inputs changed"):
        price_exposure_equity_ordinary(market, base_currency=base, fx_to_base=rates)


def test_short_premium_sign_and_absence_of_optional_premium(tmp_path):
    case = tmp_path / "case"
    shutil.copytree(_FIXTURE, case)
    original, base, rates = _selected_market(case)
    original_rows = price_exposure_equity_ordinary(original, base_currency=base, fx_to_base=rates)

    filename = case / "Input" / "portfolio.xml"
    portfolio = ET.parse(filename)
    option = portfolio.find("./Trade[@id='EQ-CALL']/EquityOptionData/OptionData")
    option.find("LongShort").text = "Short"
    portfolio.write(filename, encoding="utf-8", xml_declaration=True)
    market, base, rates = _selected_market(case)
    short = price_exposure_equity_ordinary(market, base_currency=base, fx_to_base=rates)
    assert short.npv[0].npv_local == pytest.approx(-original_rows.npv[0].npv_local, abs=1e-12)
    assert short.npv[0].npv_base == pytest.approx(-original_rows.npv[0].npv_base, abs=1e-12)
    assert short.npv[0].notional == original_rows.npv[0].notional
    assert short.cashflows[1].amount == 123.45
    assert short.cashflows[1].present_value_base > 0.0

    option.remove(option.find("Premiums"))
    portfolio.write(filename, encoding="utf-8", xml_declaration=True)
    market, base, rates = _selected_market(case)
    no_premium = price_exposure_equity_ordinary(market, base_currency=base, fx_to_base=rates)
    assert len(no_premium.cashflows) == 1
    assert no_premium.cashflows[0].flow_type == "ExpectedFlow"
    assert no_premium.npv[0].npv_local == no_premium.cashflows[0].present_value
    assert no_premium.npv[0].npv_base == no_premium.cashflows[0].present_value_base
