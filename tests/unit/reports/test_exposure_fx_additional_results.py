"""Source-backed raw Exposure EUR/USD additional-results report adapter."""

from tests.fixtures.test_source_roots import PYTHONORE_ROOT
from copy import deepcopy
from dataclasses import replace
from datetime import date
from math import log
from pathlib import Path
import shutil
from statistics import NormalDist
import xml.etree.ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.ore_trade_input import _parse_portfolio
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_fx_market import (
    _resolve_selected_market, _validate_source_engine,
)
from ingot.adapters.report_inputs.exposure_fx_source import _validate_source_portfolio
from ingot.adapters.report_inputs import exposure_fx_market
from ingot.errors import UnsupportedInputError
from ingot.domain import RunRequest, ValuationContext
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.adapters.report_inputs.exposure_fx_forward import (
    populate_exposure_fx_forward_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_option import (
    populate_exposure_fx_option_additional_results,
)
from ingot.adapters.report_inputs.exposure_fx_types import (
    ExposureFxOptionPopulation,
    ExposureFxAdditionalResultsError,
)
from ingot.reports.additional_result_serialization import render_configured_additional_results


RAW_INPUT = PYTHONORE_ROOT / 'Examples/Input'
RAW_EXPOSURE = PYTHONORE_ROOT / 'Examples/Exposure/Input'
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
    base_currency: str = "EUR",
    market_configuration: str = "xois_eur",
    input_dir: Path = RAW_EXPOSURE,
    market_config_file: Path = RAW_INPUT / "todaysmarket.xml",
) -> RunRequest:
    return RunRequest(
        ValuationContext(ASOF, base_currency),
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


def _empty_request(tmp_path: Path, *, base_currency: str = "EUR") -> RunRequest:
    return _request(tmp_path, (), base_currency=base_currency)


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


def test_forward_and_option_reports_reuse_selected_pricing_market(tmp_path, monkeypatch):
    source = RAW_EXPOSURE / "ore_fx.xml"
    original = exposure_fx_market.assemble_exposure_market
    assemblies = []

    def counted(entrypoint):
        assemblies.append(Path(entrypoint).resolve())
        return original(entrypoint)

    monkeypatch.setattr(exposure_fx_market, "assemble_exposure_market", counted)
    assembly = exposure_fx_market.assemble_exposure_market(source)
    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    request = _request(tmp_path, (trade,))
    forward = populate_exposure_fx_forward_additional_results(request, assembly=assembly)
    option = populate_exposure_fx_option_additional_results(
        _empty_request(tmp_path), assembly=assembly)

    pricing = assembly.roles["pricing"]
    calibration = assembly.roles["lgmcalibration"]
    assert assemblies == [source.resolve()]
    assert forward.market.discount_curves["EUR"] is pricing.discount_curves["EUR"]
    assert forward.market.discount_curves["USD"] is pricing.discount_curves["USD"]
    assert option.market.discount_curves["USD"] is pricing.discount_curves["USD"]
    assert forward.market.discount_curves["USD"] is not calibration.discount_curves["USD"]
    assert forward.market.fx_spots_asof[("EUR", "USD")] == pricing.fx_spots["EURUSD"]
    assert option.rows[0].instrument_results["volatility"] == pytest.approx(
        pricing.fx_volatilities["EURUSD"].volatility(option.evaluations[0].expiry), abs=1e-14,
    )
    assert forward.source_sha256 == option.source_sha256

    with pytest.raises(ExposureFxAdditionalResultsError, match="selected Exposure pricing configuration"):
        populate_exposure_fx_forward_additional_results(
            replace(request, market_configuration="ois"), assembly=assembly,
        )
    with pytest.raises(ExposureFxAdditionalResultsError, match="request marketDataFile differs"):
        populate_exposure_fx_option_additional_results(
            replace(_empty_request(tmp_path), market_data_file=tmp_path / "other-market.txt"),
            assembly=assembly,
        )


def test_exposure_fx_forward_and_option_use_configured_usd_report_base(tmp_path):
    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    forward = populate_exposure_fx_forward_additional_results(
        _request(tmp_path, (trade,), base_currency="USD"),
    )
    assert forward.market.base_currency == "USD"
    assert forward.evaluations[0].bought_fx_to_base == pytest.approx(1.132337)
    assert forward.evaluations[0].sold_fx_to_base == 1.0
    expected_usd_npv = (
        trade.bought_amount * forward.evaluations[0].bought_discount_factor * 1.132337
        - trade.sold_amount * forward.evaluations[0].sold_discount_factor
    )
    assert forward.pricing.valuations[0].npv_base == pytest.approx(expected_usd_npv, abs=1e-8)

    options = populate_exposure_fx_option_additional_results(
        _empty_request(tmp_path, base_currency="USD"),
    )
    assert options.market.base_currency == "USD"
    assert all(value.npv_base == pytest.approx(value.npv_local)
               for value in options.evaluations)
    with pytest.raises(ExposureFxAdditionalResultsError, match="local/base NPV does not reconcile"):
        replace(options, market=replace(options.market, base_currency="EUR"))
    with pytest.raises(ExposureFxAdditionalResultsError, match="different base currencies"):
        replace(forward, market=replace(forward.market, base_currency="EUR"))


def test_exposure_fx_entrypoints_reject_unquoted_report_base(tmp_path):
    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    with pytest.raises(ExposureFxAdditionalResultsError, match="supports EUR or USD report bases"):
        populate_exposure_fx_forward_additional_results(
            _request(tmp_path, (trade,), base_currency="CAD"),
        )
    with pytest.raises(ExposureFxAdditionalResultsError, match="supports EUR or USD report bases"):
        populate_exposure_fx_option_additional_results(
            _empty_request(tmp_path, base_currency="CAD"),
        )


def test_original_exposure_option_terms_are_read_only_by_scoped_adapter(tmp_path):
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

    options = populate_exposure_fx_option_additional_results(_empty_request(tmp_path))
    assert tuple(value.trade_id for value in options.evaluations) == (
        "FX_CALL_OPTION_EURUSD_10Y", "FX_PUT_OPTION_EURUSD_10Y", "FX_CALL_MATURING",
    )
    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    with pytest.raises(ExposureFxAdditionalResultsError, match="empty typed portfolio"):
        populate_exposure_fx_option_additional_results(_request(tmp_path, (trade,)))


def test_original_fx_option_adapter_rejects_changed_pricing_engine(tmp_path):
    source_input = tmp_path / "Examples" / "Input"
    source_exposure = tmp_path / "Examples" / "Exposure" / "Input"
    source_input.mkdir(parents=True)
    source_exposure.mkdir(parents=True)
    shutil.copyfile(RAW_INPUT / "todaysmarket.xml", source_input / "todaysmarket.xml")
    shutil.copyfile(RAW_EXPOSURE / "ore_fx.xml", source_exposure / "ore_fx.xml")
    shutil.copyfile(RAW_EXPOSURE / "portfolio_fx.xml", source_exposure / "portfolio_fx.xml")
    engine_path = source_input / "pricingengine.xml"
    engine = ET.parse(RAW_INPUT / "pricingengine.xml")
    engine.find("./Product[@type='FxOption']/Engine").text = "FdBlackScholesVanillaEngine"
    engine.write(engine_path, encoding="utf-8", xml_declaration=True)

    request = _request(
        tmp_path,
        (),
        input_dir=source_exposure,
        market_config_file=source_input / "todaysmarket.xml",
    )
    with pytest.raises(ExposureFxAdditionalResultsError, match="pricing engine is outside supported"):
        populate_exposure_fx_option_additional_results(request)


def test_fx_source_dispatch_is_invariant_to_entrypoint_portfolio_and_engine_filenames(tmp_path):
    examples = tmp_path / "Examples"
    shutil.copytree(PYTHONORE_ROOT / "Examples/Input", examples / "Input")
    shutil.copytree(RAW_EXPOSURE, examples / "Exposure/Input")
    input_dir = examples / "Exposure/Input"
    entrypoint = input_dir / "request-renamed.xml"
    root = ET.parse(input_dir / "ore_fx.xml").getroot()
    root.find("./Setup/Parameter[@name='portfolioFile']").text = "contracts-b.xml"
    root.find("./Setup/Parameter[@name='pricingEnginesFile']").text = "engine-b.xml"
    root.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='pricingEnginesFile']").text = "engine-b.xml"
    shutil.move(input_dir / "portfolio_fx.xml", input_dir / "contracts-b.xml")
    shutil.copyfile(examples / "Input/pricingengine.xml", input_dir / "engine-b.xml")
    ET.ElementTree(root).write(entrypoint, encoding="utf-8", xml_declaration=True)

    assembly = assemble_exposure_market(entrypoint)
    trades = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})
    request = replace(
        _request(tmp_path, trades, input_dir=input_dir,
                 market_config_file=assembly.source_files["marketConfigFile"]),
        market_data_file=assembly.source_files["marketDataFile"],
        fixing_data_file=assembly.source_files["fixingDataFile"],
        curve_config_file=assembly.source_files["curveConfigFile"],
        conventions_file=assembly.source_files["conventionsFile"],
        ore_file=entrypoint, source_files=assembly.source_files)
    ore_hash, engine_hash = _validate_source_engine(request)
    forwards, portfolio_hash = _validate_source_portfolio(request)
    resolved, _, _ = _resolve_selected_market(request, assembly)

    assert resolved.entrypoint == entrypoint.resolve()
    assert tuple(forwards) == ("FXFWD_EURUSD_10Y", "FXFWD_MATURING")
    assert len(ore_hash) == len(engine_hash) == len(portfolio_hash) == 64


def test_same_day_source_fx_forward_has_native_expired_engine_results_and_zero_npv(tmp_path):
    trade = _raw_forward_subset(tmp_path, {"FXFWD_MATURING"})[0]
    assert trade.maturity == ASOF
    population = populate_exposure_fx_forward_additional_results(_request(tmp_path, (trade,)))

    assert population.evaluations[0].maturity == ASOF
    assert population.pricing.npvs[trade.trade_id] == 0.0
    assert population.pricing.valuations[0].npv_local == 0.0
    assert population.pricing.valuations[0].npv_base == 0.0
    assert dict(population.rows[0].instrument_results) == {
        "fairForwardRate": 1.1,
        "currency[1]": "USD",
        "currency[2]": "EUR",
    }
    assert population.rows[0].event_context.event_status == "settled"
    assert population.rows[0].event_context.event_date == ASOF
    assert population.rows[0].event_context.valuation_date == ASOF
    assert population.rows[0].event_context.source_sha256 == population.source_sha256
    config_path = Path(__file__).parents[2] / "fixtures" / "additional_results" / "ore_fx_npv.xml"
    csv = render_configured_additional_results(
        parse_npv_report_config(config_path), population.rows,
    )
    assert "FXFWD_MATURING,fairForwardRate,double,1.100000000000" in csv
    assert "FXFWD_MATURING,instMultiplier,double,1.000000000000" in csv
    assert "FXFWD_MATURING,cashFlowResults[0]" not in csv


def test_original_source_options_use_ql_garman_kohlhagen_and_native_additional_results(tmp_path):
    population = populate_exposure_fx_option_additional_results(_empty_request(tmp_path))
    assert isinstance(population, ExposureFxOptionPopulation)
    call, put, expired = population.evaluations
    assert (call.expiry, call.strike, call.npv_currency, call.expired) == (
        date(2026, 3, 1), 1.1, "USD", False,
    )
    assert (put.expiry, put.strike, put.npv_currency, put.expired) == (
        date(2026, 3, 1), 1.1, "USD", False,
    )
    assert (expired.expiry, expired.strike, expired.npv_currency, expired.expired) == (
        ASOF, 1.0, "USD", True,
    )
    assert call.npv_local == pytest.approx(288852.4527052442, abs=1e-8, rel=1e-12)
    assert put.npv_local == pytest.approx(85737.73606130417, abs=1e-8, rel=1e-12)
    assert expired.npv_local == expired.npv_base == 0.0

    call_row, put_row, expired_row = population.rows
    assert call_row.multiplier == put_row.multiplier == 1_000_000.0
    assert call_row.instrument_results["spot"] == 1.132337
    assert call_row.instrument_results["strike"] == 1.1
    assert call_row.instrument_results["volatility"] == pytest.approx(0.13628, abs=1e-14)
    assert call_row.instrument_results["timeToExpiry"] == pytest.approx(10.073972602739726, abs=1e-14)
    assert call_row.instrument_results["cashFlowResults"][0].currency == ""
    assert call_row.instrument_results["cashFlowResults"][0].pay_date == date(2026, 3, 1)
    assert dict(expired_row.instrument_results) == {}
    assert expired_row.event_context.event_status == "expired"
    assert expired_row.event_context.event_date == ASOF
    assert expired_row.event_context.valuation_date == ASOF
    assert expired_row.event_context.source_sha256 == population.source_sha256

    # Independent Garman-Kohlhagen value in USD using source spot, both
    # selected pricing curves, the raw 10Y ATM volatility, and the exact expiry.
    ql_expiry = ql.Date(1, 3, 2026)
    eur_df = float(population.market.discount_curves["EUR"].discount(ql_expiry))
    usd_df = float(population.market.discount_curves["USD"].discount(ql_expiry))
    forward = 1.132337 * eur_df / usd_df
    sigma = 0.13628
    t = 10.073972602739726
    stdev = sigma * t ** 0.5
    d1 = (log(forward / 1.1) + 0.5 * sigma * sigma * t) / stdev
    d2 = d1 - stdev
    normal = NormalDist()
    call_unit = usd_df * (forward * normal.cdf(d1) - 1.1 * normal.cdf(d2))
    put_unit = usd_df * (1.1 * normal.cdf(-d2) - forward * normal.cdf(-d1))
    assert call.npv_local == pytest.approx(call_unit * 1_000_000, abs=1e-8, rel=1e-12)
    assert put.npv_local == pytest.approx(put_unit * 1_000_000, abs=1e-8, rel=1e-12)

    config_path = Path(__file__).parents[2] / "fixtures" / "additional_results" / "ore_fx_npv.xml"
    csv = render_configured_additional_results(parse_npv_report_config(config_path), population.rows)
    assert "FX_CALL_OPTION_EURUSD_10Y,isdaBaseProduct,string,Vanilla Option" in csv
    assert "FX_CALL_OPTION_EURUSD_10Y,instMultiplier,double,1000000.000000000000" in csv
    assert "FX_CALL_OPTION_EURUSD_10Y,spot,double,1.132337000000" in csv
    assert "FX_CALL_OPTION_EURUSD_10Y,cashFlowResults[0],cashflows," in csv
    assert "FX_CALL_MATURING,instMultiplier" not in csv


def test_fx_option_adapter_restores_quantlib_global_settings(tmp_path):
    settings = ql.Settings.instance()
    previous_eval = settings.evaluationDate
    previous_events = settings.includeReferenceDateEvents
    previous_cashflows = settings.includeTodaysCashFlows
    settings.evaluationDate = ql.Date(31, 12, 1999)
    settings.includeReferenceDateEvents = True
    settings.includeTodaysCashFlows = True
    try:
        populate_exposure_fx_option_additional_results(_empty_request(tmp_path))
        assert settings.evaluationDate == ql.Date(31, 12, 1999)
        assert settings.includeReferenceDateEvents is True
        assert settings.includeTodaysCashFlows is True
    finally:
        settings.evaluationDate = previous_eval
        settings.includeReferenceDateEvents = previous_events
        settings.includeTodaysCashFlows = previous_cashflows


def test_fx_option_source_uses_product_terms_and_not_fixture_membership(tmp_path):
    from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options

    source = ET.parse(RAW_EXPOSURE / "portfolio_fx.xml").getroot()
    options = [node for node in source.findall("./Trade")
               if node.findtext("./TradeType") == "FxOption"]
    for number, node in enumerate(options, start=1):
        node.set("id", f"arbitrary-option-{number}")
    extra = deepcopy(options[0])
    extra.set("id", "short-option-with-premium")
    extra.find("./FxOptionData/OptionData/LongShort").text = "Short"
    premium = ET.SubElement(extra.find("./FxOptionData/OptionData"), "Premiums")
    item = ET.SubElement(premium, "Premium")
    ET.SubElement(item, "Amount").text = "2500"
    ET.SubElement(item, "Currency").text = "USD"
    ET.SubElement(item, "PayDate").text = "2016-03-01"
    source.append(extra)
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ET.ElementTree(source).write(input_dir / "portfolio_fx.xml", encoding="utf-8")

    request = replace(_empty_request(tmp_path), input_dir=input_dir)
    contracts, digest = _source_fx_options(request)
    assert len(digest) == 64
    assert tuple(item.trade_id for item in contracts) == (
        "arbitrary-option-1", "arbitrary-option-2", "arbitrary-option-3",
        "short-option-with-premium",
    )
    short = contracts[-1]
    assert short.position == -1
    assert (short.premium_amount, short.premium_currency, short.premium_pay_date) == (
        2500.0, "USD", date(2016, 3, 1),
    )
    assert (short.exercise_dates, short.expiry, short.strike) == (
        (date(2026, 3, 1),), date(2026, 3, 1), 1.1,
    )


@pytest.mark.parametrize("mutation", ("physical", "method", "delayed"))
def test_fx_option_source_rejects_unimplemented_settlement_contracts(tmp_path, mutation):
    from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options

    source = ET.parse(RAW_EXPOSURE / "portfolio_fx.xml").getroot()
    option = next(node for node in source.findall("./Trade")
                  if node.findtext("./TradeType") == "FxOption")
    data = option.find("./FxOptionData/OptionData")
    if mutation == "physical":
        data.find("./Settlement").text = "Physical"
    elif mutation == "method":
        ET.SubElement(data, "SettlementMethod").text = "Cash"
    else:
        payment = ET.SubElement(data, "PaymentData")
        dates = ET.SubElement(payment, "Dates")
        ET.SubElement(dates, "Date").text = "2026-03-02"
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    ET.ElementTree(source).write(input_dir / "portfolio_fx.xml", encoding="utf-8")

    request = replace(_empty_request(tmp_path), input_dir=input_dir)
    with pytest.raises(ExposureFxAdditionalResultsError, match="cash-at-expiry"):
        _source_fx_options(request)


def test_fx_option_adapter_prices_dynamic_ids_short_positions_and_premiums(tmp_path):
    source = ET.parse(RAW_EXPOSURE / "portfolio_fx.xml").getroot()
    options = [node for node in source.findall("./Trade")
               if node.findtext("./TradeType") == "FxOption"]
    for number, node in enumerate(options, start=1):
        node.set("id", f"arbitrary-option-{number}")
    extra = deepcopy(options[0])
    extra.set("id", "short-option-with-premium")
    extra.find("./FxOptionData/OptionData/LongShort").text = "Short"
    premium = ET.SubElement(extra.find("./FxOptionData/OptionData"), "Premiums")
    item = ET.SubElement(premium, "Premium")
    ET.SubElement(item, "Amount").text = "2500"
    ET.SubElement(item, "Currency").text = "EUR"
    ET.SubElement(item, "PayDate").text = "2016-03-01"
    source.append(extra)

    case = tmp_path / "Examples"
    input_dir = case / "Exposure" / "Input"
    input_dir.mkdir(parents=True)
    market_dir = case / "Input"
    shutil.copytree(RAW_INPUT, market_dir)
    for path in RAW_EXPOSURE.iterdir():
        if path.is_file():
            shutil.copyfile(path, input_dir / path.name)
    ET.ElementTree(source).write(input_dir / "portfolio_fx.xml", encoding="utf-8")

    request = _request(
        tmp_path, (), input_dir=input_dir,
        market_config_file=market_dir / "todaysmarket.xml",
    )
    request = replace(
        request,
        market_data_file=market_dir / "market_20160205.txt",
        fixing_data_file=market_dir / "fixings_20160205.txt",
        curve_config_file=market_dir / "curveconfig.xml",
        conventions_file=market_dir / "conventions.xml",
    )
    population = populate_exposure_fx_option_additional_results(request)
    assert tuple(item.trade_id for item in population.evaluations) == (
        "arbitrary-option-1", "arbitrary-option-2", "arbitrary-option-3",
        "short-option-with-premium",
    )
    assert population.evaluations[-1].npv_local < 0.0
    assert population.rows[-1].multiplier == -1_000_000.0
    premium_date = ql.Date(1, 3, 2016)
    premium_pv = (
        2500.0 * population.market.discount_curves["EUR"].discount(premium_date)
        * population.market.fx_spots_asof[("EUR", "USD")]
    )
    assert population.evaluations[-1].npv_local == pytest.approx(
        -population.evaluations[0].npv_local + premium_pv, abs=1e-8,
    )


def test_caller_mutated_original_trade_terms_are_rejected_before_market_build(tmp_path):
    from dataclasses import replace

    trade = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})[0]
    mutated = replace(trade, bought_amount=trade.bought_amount + 1.0)
    with pytest.raises(ExposureFxAdditionalResultsError, match="does not exactly match"):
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
    with pytest.raises(ExposureFxAdditionalResultsError, match="pricing engine is outside supported"):
        populate_exposure_fx_forward_additional_results(request)


def test_fx_additional_results_require_source_selected_xois_eur_curves(tmp_path):
    trades = _raw_forward_subset(tmp_path, {"FXFWD_EURUSD_10Y"})
    with pytest.raises(ExposureFxAdditionalResultsError, match="selected Exposure pricing configuration"):
        populate_exposure_fx_forward_additional_results(
            _request(tmp_path, trades, market_configuration="ois"),
        )


def test_spot_lag_option_forecasts_delivery_but_discounts_expiry(tmp_path, monkeypatch):
    """Pinned AnalyticEuropeanEngine uses the option's spot-delivery date for its forward."""
    from types import SimpleNamespace
    from ingot.adapters.report_inputs import exposure_fx_option
    from ingot.market_types import BuiltMarket
    from ingot.products.fx_option import FxOptionContract

    asof, expiry = date(2025, 2, 10), date(2025, 3, 16)
    conventions = tmp_path / "conventions.xml"
    conventions.write_text("""<Conventions><FX><Id>EUR-USD-FX</Id>
      <SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
      <SpotDays>2</SpotDays><AdvanceCalendar>TARGET,US</AdvanceCalendar>
      <PointsFactor>10000</PointsFactor><SpotRelative>true</SpotRelative></FX></Conventions>""")
    terms = FxOptionContract(
        trade_id="delayed-spot-option", expiry=expiry, option_type="Call",
        bought_currency="EUR", bought_amount=1_000_000, sold_currency="USD",
        sold_amount=1_100_000, position=1, counterparty="cpty", netting_set="ns")
    qdate = ql.Date.from_date(asof)
    curves = {"EUR": ql.FlatForward(qdate, 0.02, ql.Actual365Fixed()),
              "USD": ql.FlatForward(qdate, 0.04, ql.Actual365Fixed())}
    raw = 1.12
    spot_date = ql.Date(12, 2, 2025)
    rolled = raw * curves["USD"].discount(spot_date) / curves["EUR"].discount(spot_date)
    market = BuiltMarket(asof, "USD", curves, {}, {("EUR", "USD"): rolled}, {}, {},
                         fx_spots_raw={("EUR", "USD"): raw})
    tte = (expiry - asof).days / 365
    vol = SimpleNamespace(black_vol=lambda *_: 0.1, black_variance=lambda *_: 0.01 * tte,
                          time_from_reference=lambda *_: tte)
    hashes = {key: "a" * 64 for key in (
        "curveConfigFile", "conventionsFile", "marketDataFile", "portfolioFile", "oreXml", "pricingEnginesFile")}
    assembly = SimpleNamespace(source_sha256=hashes, assert_sources_unchanged=lambda: None)
    monkeypatch.setattr(exposure_fx_option, "_validate_source_engine", lambda _: ("a" * 64, "a" * 64))
    monkeypatch.setattr(exposure_fx_option, "_source_fx_options", lambda _: ((terms,), "a" * 64))
    monkeypatch.setattr(exposure_fx_option, "_resolve_selected_market",
                        lambda *_: (assembly, market, {"EURUSD": vol}))
    request = RunRequest(
        ValuationContext(asof, "USD"), (), tmp_path, tmp_path, tmp_path / "market.txt",
        None, tmp_path / "curveconfig.xml", conventions, tmp_path / "todaysmarket.xml",
        "default", {"npv": "npv.csv"},
    )
    result = exposure_fx_option.populate_exposure_fx_option_additional_results(request)
    expiry_spot = ql.Date(18, 3, 2025)
    expected_forward = rolled * curves["EUR"].discount(expiry_spot) / curves["USD"].discount(expiry_spot)
    expiry_discount = curves["USD"].discount(ql.Date.from_date(expiry))
    expected = ql.BlackCalculator(ql.PlainVanillaPayoff(ql.Option.Call, 1.1),
                                  expected_forward, (0.01 * tte) ** 0.5, expiry_discount).value()
    assert result.evaluations[0].npv_local == pytest.approx(expected * 1_000_000)
    fields = result.rows[0].instrument_results
    assert fields["forward"] == pytest.approx(expected_forward)
    assert fields["dividendDiscount"] == pytest.approx(curves["EUR"].discount(expiry_spot))
    assert fields["riskFreeDiscount"] == pytest.approx(curves["USD"].discount(expiry_spot))
    assert fields["discountFactor"] == pytest.approx(expiry_discount)
