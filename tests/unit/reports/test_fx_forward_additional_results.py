"""Source-bound FX-forward population and event-context tests."""
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.fx_forward_additional_results import (
    populate_fx_forward_additional_results,
)
from ingot.reports.additional_result_events import AdditionalResultsEventContext
from ingot.reports.additional_result_schema import AdditionalTradeResults
from ingot.reports.additional_result_serialization import render_configured_additional_results
from ingot.reports.additional_result_values import AdditionalCashflowResult

def _fx(**overrides):
    instrument = {
        "cashFlowResults": (
            AdditionalCashflowResult(1_000_000., "EUR", date(2027, 1, 5)),
            AdditionalCashflowResult(-1_200_000., "USD", date(2027, 1, 5)),
        ),
        "fairForwardRate": 1.23456789, "currency[1]": "EUR", "currency[2]": "USD",
        "fxSpot": 1.2, "discountFactor[1]": .98, "discountFactor[2]": .96,
        "legNPV[1]": 120.0, "legNPV[2]": -100.0,
        "currentNotional": 1_000_000.0, "notionalCurrency": "USD",
    }
    instrument.update(overrides)
    return AdditionalTradeResults("A-FX", "FxForward", "DiscountingFxForwardEngine", {
        "isdaAssetClass": "Foreign Exchange", "isdaBaseProduct": "Forward",
        "isdaSubProduct": "", "isdaTransaction": "",
        "soldCurrency": "USD", "boughtCurrency": "EUR",
        "soldAmount": 1_200_000.0, "boughtAmount": 1_000_000.0,
        "valueDate": date(2027, 1, 5), "payDate": date(2027, 1, 5),
        "settlement": "Physical",
    }, instrument, multiplier=-1.0)

def _source_hashes():
    return tuple((key, "a" * 64) for key in (
        "curveconfig", "conventions", "market", "ore_fx", "portfolio", "pricingengine",
    ))

def _option_trade_data():
    return {
        "isdaAssetClass": "Foreign Exchange", "isdaBaseProduct": "Vanilla Option",
        "isdaSubProduct": "", "isdaTransaction": "",
        "boughtCurrency": "EUR", "boughtAmount": 1_000_000.0,
        "soldCurrency": "USD", "soldAmount": 1_100_000.0,
    }

def _raw_exposure_fx_forward():
    from ingot.domain import FXForward

    path = Path(__file__).parents[2] / "fixtures" / "additional_results" / "fx_forward_exposure.xml"
    node = ET.parse(path).getroot()
    data = node.find("./FxForwardData")
    envelope = node.find("./Envelope")
    assert data is not None and envelope is not None
    return FXForward(
        node.get("id"), envelope.findtext("./CounterParty"), envelope.findtext("./NettingSetId"),
        date.fromisoformat(data.findtext("./ValueDate")), data.findtext("./BoughtCurrency"),
        float(data.findtext("./BoughtAmount")), data.findtext("./SoldCurrency"),
        float(data.findtext("./SoldAmount")),
    )

def test_reduced_fx_forward_result_map_requires_matching_same_day_source_context():
    complete = _fx()
    reduced = {key: complete.instrument_results[key] for key in (
        "fairForwardRate", "currency[1]", "currency[2]",
    )}
    with pytest.raises(ValueError, match="source-bound event context"):
        AdditionalTradeResults(
            complete.trade_id, complete.product, complete.engine,
            complete.trade_data, reduced,
        )

    context = AdditionalResultsEventContext.bind(
        trade_id=complete.trade_id,
        product="FxForward",
        event_status="settled",
        event_date=date(2026, 1, 5),
        valuation_date=date(2026, 1, 5),
        source_sha256=_source_hashes(),
        trade_data=complete.trade_data,
    )
    with pytest.raises(ValueError, match="pay date on the valuation date"):
        AdditionalTradeResults(
            complete.trade_id, complete.product, complete.engine,
            complete.trade_data, reduced, complete.multiplier, context,
        )

    bad_value_date = {**complete.trade_data, "valueDate": date(2028, 1, 6)}
    same_day_context = AdditionalResultsEventContext.bind(
        trade_id=complete.trade_id,
        product="FxForward",
        event_status="settled",
        event_date=date(2027, 1, 5),
        valuation_date=date(2027, 1, 5),
        source_sha256=_source_hashes(),
        trade_data=bad_value_date,
    )
    with pytest.raises(ValueError, match="pay date on the valuation date"):
        AdditionalTradeResults(
            complete.trade_id, complete.product, complete.engine,
            bad_value_date, reduced, complete.multiplier, same_day_context,
        )

def test_empty_fx_option_result_map_requires_matching_expired_source_context():
    from dataclasses import replace

    data = _option_trade_data()
    with pytest.raises(ValueError, match="source-bound event context"):
        AdditionalTradeResults(
            "FX_OPTION", "FxOption", "AnalyticEuropeanEngine", data, {},
        )

    future_context = AdditionalResultsEventContext.bind(
        trade_id="FX_OPTION",
        product="FxOption",
        event_status="expired",
        event_date=date(2027, 1, 5),
        valuation_date=date(2026, 1, 5),
        source_sha256=_source_hashes(),
        trade_data=data,
    )
    with pytest.raises(ValueError, match="must have expired by valuation date"):
        AdditionalTradeResults(
            "FX_OPTION", "FxOption", "AnalyticEuropeanEngine", data, {},
            1_000_000.0, future_context,
        )

    expired_context = AdditionalResultsEventContext.bind(
        trade_id="FX_OPTION",
        product="FxOption",
        event_status="expired",
        event_date=date(2026, 1, 5),
        valuation_date=date(2026, 1, 5),
        source_sha256=_source_hashes(),
        trade_data=data,
    )
    changed_data = {**data, "soldAmount": 1_200_000.0}
    with pytest.raises(ValueError, match="do not match the bound source trade data"):
        AdditionalTradeResults(
            "FX_OPTION", "FxOption", "AnalyticEuropeanEngine", changed_data, {},
            1_000_000.0, expired_context,
        )
    other_source = replace(
        expired_context,
        source_sha256=tuple((key, "b" * 64) for key, _ in expired_context.source_sha256),
    )
    with pytest.raises(ValueError, match="do not match the bound source trade data"):
        AdditionalTradeResults(
            "FX_OPTION", "FxOption", "AnalyticEuropeanEngine", data, {},
            1_000_000.0, other_source,
        )

def test_raw_exposure_fx_forward_populates_source_allowlisted_results_from_engine_inputs():
    import QuantLib as ql

    from ingot.domain import EvaluatedFXForward
    from ingot.market_types import BuiltMarket
    from ingot.ore_definitions.npv import parse_npv_report_config

    trade = _raw_exposure_fx_forward()
    asof = date(2016, 2, 5)
    pay_date = date(2026, 3, 3)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    eur = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    usd = ql.FlatForward(ql_asof, 0.04, ql.Actual365Fixed())
    spot = 1.13  # USD per EUR, as represented by the selected EUR/USD market object.
    market = BuiltMarket(
        asof, "EUR", {"EUR": eur, "USD": usd}, {},
        {("EUR", "USD"): spot}, {}, {},
    )
    ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    evaluated = EvaluatedFXForward(
        trade.trade_id, eur.discount(ql_pay), usd.discount(ql_pay), 1.0, 1.0 / spot,
        "USD", "EUR", trade.bought_amount, pay_date,
    )
    results = populate_fx_forward_additional_results(trade, evaluated, market, multiplier=-1.0)

    fair = spot * eur.discount(ql_pay) / usd.discount(ql_pay)
    assert results.trade_id == "FXFWD_EURUSD_10Y"
    assert results.trade_data["valueDate"] == date(2026, 3, 1)
    assert results.trade_data["payDate"] == pay_date
    assert results.instrument_results["currency[1]"] == "USD"
    assert results.instrument_results["currency[2]"] == "EUR"
    assert results.instrument_results["fairForwardRate"] == pytest.approx(fair, rel=1e-14)
    assert results.instrument_results["legNPV[1]"] == pytest.approx(-1_100_000 * usd.discount(ql_pay))
    assert results.instrument_results["legNPV[2]"] == pytest.approx(1_000_000 * fair * usd.discount(ql_pay))
    assert results.instrument_results["notionalCurrency"] == "EUR"
    assert results.instrument_results["cashFlowResults"] == (
        AdditionalCashflowResult(1_000_000.0, "EUR", pay_date),
        AdditionalCashflowResult(-1_100_000.0, "USD", pay_date),
    )

    config_path = Path(__file__).parents[2] / "fixtures" / "additional_results" / "ore_fx_npv.xml"
    config = parse_npv_report_config(config_path)
    csv = render_configured_additional_results(config, (results,))
    assert "FXFWD_EURUSD_10Y,valueDate,date,2026-03-01" in csv
    assert "FXFWD_EURUSD_10Y,payDate,date,2026-03-03" in csv
    assert "FXFWD_EURUSD_10Y,cashFlowResults[0],cashflows,1000000.000000000000 EUR @ 2026-03-03" in csv
    assert "FXFWD_EURUSD_10Y,cashFlowResults[1],cashflows,-1100000.000000000000 USD @ 2026-03-03" in csv
    assert "FXFWD_EURUSD_10Y,instMultiplier,double,-1.000000000000" in csv

    with pytest.raises(ValueError, match="unsupported additional result key"):
        AdditionalTradeResults(
            results.trade_id, results.product, results.engine,
            {**results.trade_data, "inventedField": 1.0},
            results.instrument_results, results.multiplier,
        )

def test_raw_exposure_fx_forward_adapter_rejects_unbound_or_inconsistent_market_data():
    import QuantLib as ql

    from ingot.domain import EvaluatedFXForward
    from ingot.market_types import BuiltMarket

    trade = _raw_exposure_fx_forward()
    asof, pay_date = date(2016, 2, 5), date(2026, 3, 3)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    eur = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    usd = ql.FlatForward(ql_asof, 0.04, ql.Actual365Fixed())
    market = BuiltMarket(asof, "EUR", {"EUR": eur, "USD": usd}, {},
                         {("EUR", "USD"): 1.13}, {}, {})
    evaluated = EvaluatedFXForward(
        trade.trade_id, eur.discount(ql_pay) * 0.9, usd.discount(ql_pay),
        1.0, 1.0 / 1.13, "USD", "EUR", trade.bought_amount, pay_date,
    )
    with pytest.raises(ValueError, match="discount factors do not match"):
        populate_fx_forward_additional_results(trade, evaluated, market)

    no_direct_spot = BuiltMarket(asof, "EUR", {"EUR": eur, "USD": usd}, {},
                                 {("USD", "EUR"): 1.0 / 1.13}, {}, {})
    evaluated = EvaluatedFXForward(
        trade.trade_id, eur.discount(ql_pay), usd.discount(ql_pay),
        1.0, 1.0 / 1.13, "USD", "EUR", trade.bought_amount, pay_date,
    )
    with pytest.raises(ValueError, match="require direct market spot"):
        populate_fx_forward_additional_results(trade, evaluated, no_direct_spot)

def test_raw_exposure_fx_results_reject_fx_to_base_scale_drift_before_report_join():
    import QuantLib as ql

    from ingot.domain import EvaluatedFXForward, ValuationContext
    from ingot.market_types import BuiltMarket
    from ingot.pricing import price

    trade = _raw_exposure_fx_forward()
    asof, pay_date = date(2016, 2, 5), date(2026, 3, 3)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    eur = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    usd = ql.FlatForward(ql_asof, 0.04, ql.Actual365Fixed())
    spot = 1.13
    market = BuiltMarket(asof, "EUR", {"EUR": eur, "USD": usd}, {},
                         {("EUR", "USD"): spot}, {}, {})
    good = EvaluatedFXForward(
        trade.trade_id, eur.discount(ql_pay), usd.discount(ql_pay),
        1.0, 1.0 / spot, "USD", "EUR", trade.bought_amount, pay_date,
    )
    # Both factors are doubled, so their ratio still matches the direct EUR/USD
    # source spot. Pricing would nevertheless double the base-currency NPV.
    bad = EvaluatedFXForward(
        trade.trade_id, good.bought_discount_factor, good.sold_discount_factor,
        2.0 * good.bought_fx_to_base, 2.0 * good.sold_fx_to_base,
        good.npv_currency, good.notional_currency, good.notional, pay_date,
    )
    context = ValuationContext(asof, "EUR")
    good_priced = price(context, (trade,), (good,), market)
    bad_priced = price(context, (trade,), (bad,), market)
    assert bad_priced.npvs[trade.trade_id] == pytest.approx(
        2.0 * good_priced.npvs[trade.trade_id], rel=1e-14, abs=1e-9,
    )

    with pytest.raises(ValueError, match="evaluated EUR FX-to-base factor.*market base EUR"):
        populate_fx_forward_additional_results(trade, bad, market)


def test_fx_additional_results_bind_traded_spot_independently_of_third_currency_reporting():
    import QuantLib as ql
    from dataclasses import replace

    from ingot.domain import EvaluatedFXForward
    from ingot.market_types import BuiltMarket

    trade = _raw_exposure_fx_forward()
    asof, pay_date = date(2016, 2, 5), date(2026, 3, 3)
    ql_asof = ql.Date(asof.day, asof.month, asof.year)
    ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
    eur = ql.FlatForward(ql_asof, 0.02, ql.Actual365Fixed())
    usd = ql.FlatForward(ql_asof, 0.04, ql.Actual365Fixed())
    market = BuiltMarket(asof, "GBP", {"EUR": eur, "USD": usd}, {},
                         {("EUR", "USD"): 1.13, ("EUR", "GBP"):.8, ("USD","GBP"):.7}, {}, {})
    evaluated = EvaluatedFXForward(
        trade.trade_id, eur.discount(ql_pay), usd.discount(ql_pay), .8, .7,
        "USD", "EUR", trade.bought_amount, pay_date, bought_fx_to_sold=1.13,
    )
    result = populate_fx_forward_additional_results(trade,evaluated,market)
    assert result.instrument_results["fxSpot"] == 1.13
    with pytest.raises(ValueError, match="evaluated traded cross"):
        populate_fx_forward_additional_results(trade,replace(evaluated,bought_fx_to_sold=1.14),market)


def test_future_cash_forward_uses_fixing_delivery_and_explicit_payment_dates(tmp_path):
    """Exercise the legacy ordinary report route against the shared cash FX kernel."""
    import QuantLib as ql
    from ingot.adapters.product_inputs.ore_fx_forward import parse_fx_forward_data
    from ingot.adapters.report_inputs.exposure_fx_market import _evaluations
    from ingot.market_types import BuiltMarket
    from ingot.domain import RunRequest, ValuationContext
    from ingot.pricing import price

    asof = date(2025, 2, 10)
    conventions = tmp_path / "conventions.xml"
    conventions.write_text("""<Conventions><FX><Id>EUR-USD-FX</Id>
      <SourceCurrency>EUR</SourceCurrency><TargetCurrency>USD</TargetCurrency>
      <SpotDays>2</SpotDays><AdvanceCalendar>TARGET,US</AdvanceCalendar>
      <PointsFactor>10000</PointsFactor><SpotRelative>true</SpotRelative></FX></Conventions>""")
    raw = ET.fromstring("""<FxForwardData>
      <ValueDate>2025-03-16</ValueDate><BoughtCurrency>EUR</BoughtCurrency>
      <BoughtAmount>1000000</BoughtAmount><SoldCurrency>USD</SoldCurrency>
      <SoldAmount>1100000</SoldAmount><Settlement>Cash</Settlement>
      <SettlementData><Currency>USD</Currency><FXIndex>FX-TR20H-EUR-USD</FXIndex>
      <Date>2025-03-20</Date><Rules><PaymentLag>2D</PaymentLag>
        <PaymentCalendar>USD</PaymentCalendar><PaymentConvention>Following</PaymentConvention>
      </Rules></SettlementData></FxForwardData>""")
    trade = parse_fx_forward_data(raw, trade_id="cash-forward", counterparty="cpty",
                                  netting_set="ns", conventions_file=conventions)
    assert trade.fixing_date == date(2025, 3, 14)
    assert trade.payment_date == date(2025, 3, 20)
    qdate = ql.Date.from_date(asof)
    curves = {"EUR": ql.FlatForward(qdate, 0.02, ql.Actual365Fixed()),
              "USD": ql.FlatForward(qdate, 0.04, ql.Actual365Fixed())}
    raw_spot = 1.12
    asof_spot = ql.Date(12, 2, 2025)
    rolled = raw_spot * curves["USD"].discount(asof_spot) / curves["EUR"].discount(asof_spot)
    market = BuiltMarket(
        asof, "USD", curves, {}, {("EUR", "USD"): rolled}, {},
        {"discount:EUR": {"curve_id": "native-eur"}, "discount:USD": {"curve_id": "collateral-usd"}},
        fx_spots_raw={("EUR", "USD"): raw_spot},
    )
    request = RunRequest(
        ValuationContext(asof, "USD"), (trade,), tmp_path, tmp_path, tmp_path / "market.txt",
        None, tmp_path / "curveconfig.xml", conventions, tmp_path / "todaysmarket.xml",
        "default", {"npv": "npv.csv"},
    )
    evaluated, = _evaluations(request, market)
    settlement = ql.Date(18, 3, 2025)
    pay = ql.Date(20, 3, 2025)
    expected_forward = rolled * curves["EUR"].discount(settlement) / curves["USD"].discount(settlement)
    expected_pv = (1_000_000 * expected_forward - 1_100_000) * curves["USD"].discount(pay)
    assert evaluated.cash_fixing_forward == pytest.approx(expected_forward, rel=1e-13)
    assert evaluated.maturity == trade.payment_date
    assert price(request.context, (trade,), (evaluated,), market).npvs[trade.trade_id] == pytest.approx(expected_pv)
    report = populate_fx_forward_additional_results(trade, evaluated, market)
    assert report.trade_data["isdaBaseProduct"] == "NDF"
    assert report.trade_data["fixingDate"] == trade.fixing_date
    assert report.instrument_results["fairForwardRate"] == pytest.approx(1 / expected_forward)
    assert report.instrument_results["currentNotional"] == 1_100_000
    flows = report.instrument_results["cashFlowResults"]
    assert [flow.currency for flow in flows] == ["USD", "USD"]
    assert [flow.amount for flow in flows] == pytest.approx([1_000_000 * expected_forward, -1_100_000])
