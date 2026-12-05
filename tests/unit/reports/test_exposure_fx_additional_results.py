"""Source-backed raw Exposure EUR/USD additional-results report adapter."""
from copy import deepcopy
from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import UnsupportedInputError, _parse_portfolio
from ingot.domain import RunRequest, ValuationContext
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.additional_results import render_configured_additional_results
from ingot.reports.exposure_fx_additional_results import (
    ExposureFxAdditionalResultsError,
    populate_exposure_fx_forward_additional_results,
)


RAW_INPUT = Path("/private/tmp/pythonore-e2dff507c/Examples/Input")
RAW_EXPOSURE = Path("/private/tmp/pythonore-e2dff507c/Examples/Exposure/Input")
ASOF = date(2016, 2, 5)


def _raw_forward_subset(tmp_path: Path, trade_ids: set[str]):
    source = ET.parse(RAW_EXPOSURE / "portfolio_fx.xml").getroot()
    portfolio = ET.Element("Portfolio")
    found = set()
    for node in source.findall("./Trade"):
        if node.get("id") not in trade_ids:
            continue
        portfolio.append(deepcopy(node))
        found.add(node.get("id"))
    assert found == trade_ids
    path = tmp_path / "portfolio_subset.xml"
    ET.ElementTree(portfolio).write(path, encoding="utf-8", xml_declaration=True)
    return _parse_portfolio(path)


def _request(
    tmp_path: Path,
    trades,
    *,
    market_configuration: str = "xois_eur",
    input_dir: Path = RAW_EXPOSURE,
    market_config_file: Path = RAW_INPUT / "todaysmarket.xml",
) -> RunRequest:
    return RunRequest(
        ValuationContext(ASOF, "EUR"),
        tuple(trades),
        input_dir,
        tmp_path / "Output",
        RAW_INPUT / "market_20160205.txt",
        RAW_INPUT / "fixings_20160205.txt",
        RAW_INPUT / "curveconfig.xml",
        RAW_INPUT / "conventions.xml",
        market_config_file,
        market_configuration,
        {"npv": "npv.csv"},
    )


def test_original_exposure_fx_forward_uses_source_curves_fx_and_reports_npv(tmp_path):
    trades = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})
    trade = trades[0]
    assert (trade.counterparty, trade.netting_set, trade.maturity,
            trade.bought_currency, trade.bought_amount,
            trade.sold_currency, trade.sold_amount) == (
        "CPTY_A", "CPTY_A", date(2026, 3, 1), "EUR", 1_000_000.0,
        "USD", 1_100_000.0,
    )

    population = populate_exposure_fx_forward_additional_results(_request(tmp_path, trades))
    assert tuple(row.trade_id for row in population.rows) == ("FXFWD_EURUSD_10Y",)
    assert population.market.base_currency == "EUR"
    assert population.market.fx_spots_asof[("EUR", "USD")] == 1.132337
    assert population.market.provenance["discount:EUR"]["curve_id"] == "EUR1D"
    assert population.market.provenance["discount:USD"]["curve_id"] == "USD-IN-EUR"
    assert population.market.provenance["fxspot:EUR/USD"]["source_quote_id"] == "FX/RATE/EUR/USD"
    assert dict(population.source_sha256) == {
        "curveconfig": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
        "conventions": "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef",
        "market": "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa",
        "ore_fx": "762cf6cec5b1f67135c99e606986b8073ad3454ad815d70e6fad094412088cb3",
        "portfolio": "c0003e6b9d4f4701a0a39a6bd0a6aab30f89b6dddc1059ab55eee0762f9e0660",
        "pricingengine": "dc2eb9910b26740009dbf8ff7e04a1b00251a5b26b005f97b2534c267d1e148d",
    }

    evaluated = population.evaluations[0]
    row = population.rows[0]
    assert evaluated.maturity == date(2026, 3, 2)
    assert evaluated.bought_discount_factor == pytest.approx(0.9599486341257362, abs=1e-13)
    assert evaluated.sold_discount_factor == pytest.approx(0.8034969082112079, abs=1e-13)
    assert row.trade_data["valueDate"] == date(2026, 3, 1)
    assert row.trade_data["payDate"] == date(2026, 3, 2)
    assert row.instrument_results["fxSpot"] == 1.132337
    assert row.instrument_results["discountFactor[1]"] == pytest.approx(evaluated.sold_discount_factor)
    assert row.instrument_results["discountFactor[2]"] == pytest.approx(evaluated.bought_discount_factor)
    assert row.instrument_results["fairForwardRate"] == pytest.approx(
        1.132337 * evaluated.bought_discount_factor / evaluated.sold_discount_factor,
        rel=1e-14,
    )
    expected_eur_npv = (
        trade.bought_amount * evaluated.bought_discount_factor * evaluated.bought_fx_to_base
        - trade.sold_amount * evaluated.sold_discount_factor * evaluated.sold_fx_to_base
    )
    assert population.pricing.npvs[trade.trade_id] == pytest.approx(expected_eur_npv, abs=1e-10, rel=1e-12)
    assert population.pricing.npvs[trade.trade_id] == pytest.approx(179397.7919009138, abs=1e-8)
    assert population.pricing.valuations[0].npv_base == pytest.approx(expected_eur_npv, abs=1e-10, rel=1e-12)

    config_path = Path(__file__).parents[2] / "fixtures" / "additional_results" / "ore_fx_npv.xml"
    csv = render_configured_additional_results(
        parse_npv_report_config(config_path),
        population.rows,
    )
    assert "FXFWD_EURUSD_10Y,valueDate,date,2026-03-01" in csv
    assert "FXFWD_EURUSD_10Y,payDate,date,2026-03-02" in csv
    assert "FXFWD_EURUSD_10Y,fxSpot,double,1.132337000000" in csv
    assert "FXFWD_EURUSD_10Y,fairForwardRate,double,1.352818343682" in csv


def test_original_exposure_unsupported_options_and_expired_forward_fail_closed(tmp_path):
    raw_portfolio = RAW_EXPOSURE / "portfolio_fx.xml"
    all_source_forwards = _raw_forward_subset(
        tmp_path, {"FXFWD_EURUSD_10Y", "FXFWD_MATURING"},
    )
    assert tuple(trade.trade_id for trade in all_source_forwards) == (
        "FXFWD_EURUSD_10Y", "FXFWD_MATURING",
    )
    assert tuple(trade.trade_id for trade in all_source_forwards if trade.maturity > ASOF) == (
        "FXFWD_EURUSD_10Y",
    )
    with pytest.raises(UnsupportedInputError, match="unsupported trade type 'fxoption'"):
        _parse_portfolio(raw_portfolio)

    expired = _raw_forward_subset(tmp_path, {"FXFWD_MATURING"})
    assert expired[0].maturity == ASOF
    with pytest.raises(ExposureFxAdditionalResultsError, match="settled at the valuation date"):
        populate_exposure_fx_forward_additional_results(_request(tmp_path, expired))


def test_caller_mutated_original_trade_terms_are_rejected_before_market_build(tmp_path):
    from dataclasses import replace

    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    mutated = replace(trade, bought_amount=trade.bought_amount + 1.0)
    with pytest.raises(ExposureFxAdditionalResultsError, match="does not exactly match portfolio_fx.xml"):
        populate_exposure_fx_forward_additional_results(_request(tmp_path, (mutated,)))


def test_caller_mutated_original_fx_engine_is_rejected(tmp_path):
    source_input = tmp_path / "Examples" / "Input"
    source_exposure = tmp_path / "Examples" / "Exposure" / "Input"
    source_input.mkdir(parents=True)
    source_exposure.mkdir(parents=True)
    shutil.copyfile(RAW_INPUT / "todaysmarket.xml", source_input / "todaysmarket.xml")
    shutil.copyfile(RAW_EXPOSURE / "ore_fx.xml", source_exposure / "ore_fx.xml")
    shutil.copyfile(RAW_EXPOSURE / "portfolio_fx.xml", source_exposure / "portfolio_fx.xml")
    engine_path = source_input / "pricingengine.xml"
    engine = ET.parse(RAW_INPUT / "pricingengine.xml")
    engine.find("./Product[@type='FxForward']/Engine").text = "AnalyticEuropeanEngine"
    engine.write(engine_path, encoding="utf-8", xml_declaration=True)

    trades = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})
    request = _request(
        tmp_path,
        trades,
        input_dir=source_exposure,
        market_config_file=source_input / "todaysmarket.xml",
    )
    with pytest.raises(ExposureFxAdditionalResultsError, match="pricingengine.xml differs from pinned"):
        populate_exposure_fx_forward_additional_results(request)


def test_fx_additional_results_require_source_selected_xois_eur_curves(tmp_path):
    trades = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})
    with pytest.raises(ExposureFxAdditionalResultsError, match="selected Exposure pricing configuration"):
        populate_exposure_fx_forward_additional_results(
            _request(tmp_path, trades, market_configuration="ois"),
        )
