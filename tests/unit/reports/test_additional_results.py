"""Native ORE additional-results row contract, without a native engine run."""
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from ingot.reports.additional_results import (
    ADDITIONAL_RESULTS_FILENAME, AdditionalCashflowResult, AdditionalResultsEventContext,
    AdditionalTradeResults,
    NativeAdditionalResult, NativeAdditionalResultSet,
    populate_fx_forward_additional_results, render_additional_results, render_configured_additional_results,
    render_native_additional_results,
)


def _swap(**overrides):
    data = {
        "startDate": "2026-01-05", "isdaAssetClass": "Interest Rate",
        "isdaBaseProduct": "IR Swap", "isdaSubProduct": "", "isdaTransaction": "",
        "legType[1]": "Fixed", "legType[2]": "Floating",
        "isPayer[1]": True, "isPayer[2]": False,
        "notionalCurrency[1]": "EUR", "notionalCurrency[2]": "EUR",
        "legNPV[1]": -20.125, "legNPV[2]": 21.25,
        "PV01[1]": 0.1234567, "atmForward": 0.03125,
        "amount[1]": -15000.0, "amount[2]": 16000.0,
        "paymentDate[1]": "2027-01-05", "paymentDate[2]": "2027-01-05",
        "currentNotional[1]": 1000000.0, "currentNotional[2]": 1000000.0,
        "rate[1]": 0.03, "rate[2]": 0.031,
        "index[2]": "EUR-EURIBOR-6M", "spread[2]": 0.001,
    }
    data.update(overrides)
    return AdditionalTradeResults("B-SWAP", "Swap", "DiscountingSwapEngine", data, {})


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


def test_ore_header_sorted_trade_then_sorted_source_and_instrument_keys():
    csv = render_additional_results((_swap(), _fx()), precision=12)
    lines = csv.splitlines()
    assert ADDITIONAL_RESULTS_FILENAME == "additional_results.csv"
    assert lines[0] == "#TradeId,ResultId,ResultType,ResultValue"
    assert lines[1] == "A-FX,boughtAmount,double,1000000.000000000000"
    assert "A-FX,payDate,date,2027-01-05" in lines
    assert "A-FX,fairForwardRate,double,1.234567890000" in lines
    assert "A-FX,instMultiplier,double,-1.000000000000" in lines
    assert "A-FX,cashFlowResults[0],cashflows,1000000.000000000000 EUR @ 2027-01-05" in lines
    assert "A-FX,cashFlowResults[1],cashflows,-1200000.000000000000 USD @ 2027-01-05" in lines
    assert "B-SWAP,isPayer[1],bool,true" in lines
    assert "B-SWAP,PV01[1],double,0.123456700000" in lines
    assert "B-SWAP,startDate,string,2026-01-05" in lines
    assert "B-SWAP,index[2],string,EUR-EURIBOR-6M" in lines
    assert "B-SWAP,paymentDate[1],string,2027-01-05" in lines
    first_swap = next(i for i, line in enumerate(lines) if line.startswith("B-SWAP,"))
    assert all(line.startswith("A-FX,") for line in lines[1:first_swap])
    assert all(line.startswith("B-SWAP,") for line in lines[first_swap:])
    assert lines.index("A-FX,instMultiplier,double,-1.000000000000") > lines.index(
        "A-FX,fxSpot,double,1.200000000000")
    assert not any("B-SWAP,instMultiplier," in line for line in lines)


def test_default_precision_and_no_empty_placeholder_report():
    assert "B-SWAP,legNPV[1],double,-20.125000" in render_additional_results((_swap(),))
    with pytest.raises(ValueError, match="computed AdditionalTradeResults"):
        render_additional_results(())
    incomplete = {"legNPV[1]": 1.0}
    with pytest.raises(ValueError, match="missing required"):
        AdditionalTradeResults("x", "Swap", "DiscountingSwapEngine", incomplete, {})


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


@pytest.mark.parametrize("bad", ["vega", "arbitraryResult"])
def test_unsupported_native_or_unknown_engine_result_fails_closed(bad):
    with pytest.raises(ValueError, match="unsupported additional result key"):
        _fx(**{bad: [1.0]})


def test_unsupported_product_engine_and_bad_values_fail_closed():
    with pytest.raises(ValueError, match="unsupported additional-results product"):
        AdditionalTradeResults("C-CAP", "CapFloor", "BlackCapFloorEngine", {}, {})
    with pytest.raises(ValueError, match="unsupported Swap additional-results engine"):
        AdditionalTradeResults("B-SWAP", "Swap", "AMC", {}, {})
    with pytest.raises(ValueError, match="finite double"):
        _swap(**{"legNPV[1]": float("nan")})
    with pytest.raises(ValueError, match="boolean"):
        _swap(**{"isPayer[1]": "true"})
    with pytest.raises(ValueError, match="one fixed and one floating"):
        _swap(**{"legType[1]": ""})
    with pytest.raises(ValueError, match="cross-currency swap"):
        _swap(**{"notionalCurrency[2]": "USD"})
    with pytest.raises(ValueError, match="one fixed and one floating"):
        _swap(**{"legType[2]": "Fixed"})
    with pytest.raises(ValueError, match="fixed swap leg"):
        _swap(**{"index[1]": "EUR-EURIBOR-6M"})
    with pytest.raises(ValueError, match="ISDA taxonomy"):
        _swap(**{"isdaBaseProduct": "Unknown"})
    with pytest.raises(ValueError, match="CashFlowResults vector"):
        _fx(**{"cashFlowResults": ()})
    with pytest.raises(ValueError, match="pay-date currencies"):
        _fx(**{"cashFlowResults": (
            AdditionalCashflowResult(1.0, "EUR", date(2027, 1, 5)),
            AdditionalCashflowResult(-1.0, "EUR", date(2027, 1, 5)),
        )})
    with pytest.raises(ValueError, match="duplicate additional-results trade id"):
        render_additional_results((_swap(), _swap()))
    with pytest.raises(ValueError, match="additionalResultsReportPrecision"):
        render_additional_results((_swap(),), precision=-1)
    with pytest.raises(ValueError, match="additionalResultsReportPrecision"):
        render_additional_results((_swap(),), precision=True)


def test_input_configuration_requests_separate_additional_report():
    # Reduced literal fragment of pinned Examples/Exposure/Input/ore_fx.xml.
    from xml.etree import ElementTree as ET

    xml = ET.fromstring('''<Analytic type="npv"><Parameter name="outputFileName">npv.csv</Parameter>
      <Parameter name="additionalResults">Y</Parameter>
      <Parameter name="additionalResultsReportPrecision">12</Parameter></Analytic>''')
    params = {child.get("name"): child.text for child in xml}
    assert params == {
        "outputFileName": "npv.csv", "additionalResults": "Y",
        "additionalResultsReportPrecision": "12",
    }
    assert ADDITIONAL_RESULTS_FILENAME != params["outputFileName"]


def test_typed_native_contract_covers_fx_capfloor_cross_currency_and_swaption_rows():
    fx = NativeAdditionalResultSet(
        "FXFWD_EURUSD_10Y",
        {"soldCurrency": NativeAdditionalResult("string", "USD")},
        {
            "cashFlowResults": NativeAdditionalResult("vector_cashflows", (
                AdditionalCashflowResult(-1_000_000.0, "USD", date(2027, 1, 5)),
                AdditionalCashflowResult(910_000.0, "EUR", date(2027, 1, 5)),
            )),
        },
        multiplier=-1.0,
    )
    cap = NativeAdditionalResultSet(
        "cap_01",
        {
            "legType": NativeAdditionalResult("string", "Floating"),
            "amounts": NativeAdditionalResult("vector_double", (12.5, 13.25)),
            "paymentDates": NativeAdditionalResult("vector_date", (
                date(2027, 1, 5), date(2028, 1, 5),
            )),
        },
        {"optionletsPrice": NativeAdditionalResult("vector_double", (0.25, 0.5))},
    )
    ccs = NativeAdditionalResultSet(
        "XCCY_Swap_EUR_USD",
        {"notionalCurrency[2]": NativeAdditionalResult("string", "USD")},
        {"legNPV[2]": NativeAdditionalResult("double", -175.25)},
    )
    swaption = NativeAdditionalResultSet(
        "EuropeanSwaptionPhysical",
        {"legType[1]": NativeAdditionalResult("string", "Fixed")},
        {"probabilities": NativeAdditionalResult("vector_double", (0.1, 0.2, 0.7))},
    )
    csv = render_native_additional_results((swaption, cap, ccs, fx), precision=12)
    assert csv.startswith("#TradeId,ResultId,ResultType,ResultValue\n")
    assert "FXFWD_EURUSD_10Y,cashFlowResults[0],cashflows,-1000000.000000000000 USD @ 2027-01-05" in csv
    assert "FXFWD_EURUSD_10Y,cashFlowResults[1],cashflows,910000.000000000000 EUR @ 2027-01-05" in csv
    assert "FXFWD_EURUSD_10Y,instMultiplier,double,-1.000000000000" in csv
    assert "cap_01,amounts[0],double,12.500000000000" in csv
    assert "cap_01,paymentDates[1],date,2028-01-05" in csv
    assert "cap_01,optionletsPrice[1],double,0.500000000000" in csv
    assert "XCCY_Swap_EUR_USD,legNPV[2],double,-175.250000000000" in csv
    assert "EuropeanSwaptionPhysical,probabilities[2],double,0.700000000000" in csv


def test_native_result_sections_match_trade_instrument_and_coupon_order():
    results = NativeAdditionalResultSet(
        "CAP",
        {"zTrade": NativeAdditionalResult("bool", False)},
        {"vega": NativeAdditionalResult("double", 1.25)},
        multiplier=2.0,
        coupon_results={"fixingDate[0][1]": NativeAdditionalResult("date", date(2026, 1, 5))},
    )
    lines = render_native_additional_results((results,), precision=2).splitlines()
    assert lines == [
        "#TradeId,ResultId,ResultType,ResultValue",
        "CAP,zTrade,bool,false",
        "CAP,instMultiplier,double,2.00",
        "CAP,vega,double,1.25",
        "CAP,fixingDate[0][1],date,2026-01-05",
    ]


def test_native_result_types_and_delimiters_fail_closed():
    for kind in ("array", "matrix", "currency", "result_type_map", "unsupported_type", "vector_bool"):
        with pytest.raises(ValueError, match="unsupported native additional-results type"):
            NativeAdditionalResult(kind, ())
    with pytest.raises(ValueError, match="delimiter altered"):
        NativeAdditionalResult("vector_string", ("value,with comma",))
    with pytest.raises(ValueError, match="native signed int"):
        NativeAdditionalResult("int", True)
    with pytest.raises(ValueError, match="nonnegative native size"):
        NativeAdditionalResult("size", -1)
    with pytest.raises(ValueError, match="instMultiplier is generated"):
        NativeAdditionalResultSet("CAP", {}, {"instMultiplier": NativeAdditionalResult("double", 1.0)})
    with pytest.raises(ValueError, match="finite double"):
        NativeAdditionalResult("double", float("inf"))
    with pytest.raises(ValueError, match="at least one result"):
        NativeAdditionalResultSet("EMPTY", {}, {})


def test_quantlib_null_real_matches_native_blank_and_cashflow_marker_output():
    import QuantLib as ql

    null_real = ql.nullDouble()
    result = NativeAdditionalResultSet(
        "NULLS",
        {
            "scalarNull": NativeAdditionalResult("double", null_real),
            "vectorNull": NativeAdditionalResult("vector_double", (1.25, null_real)),
        },
        {
            "cashFlowResults": NativeAdditionalResult("vector_cashflows", (
                AdditionalCashflowResult(null_real, "EUR", date(2027, 1, 5)),
            )),
        },
    )
    lines = render_native_additional_results((result,), precision=2).splitlines()
    assert "NULLS,scalarNull,double," in lines
    assert "NULLS,vectorNull[0],double,1.25" in lines
    assert "NULLS,vectorNull[1],double," in lines
    assert "NULLS,cashFlowResults[0],cashflows,? EUR @ 2027-01-05" in lines


def test_configured_renderer_uses_parsed_precision_and_requires_both_npv_switches():
    from pathlib import Path

    from ingot.ore_definitions.npv import parse_npv_report_config

    fixture = Path(__file__).parents[2] / "fixtures" / "additional_results" / "ore_capfloor_npv.xml"
    config = parse_npv_report_config(fixture)
    result = NativeAdditionalResultSet(
        "cap_01", {}, {"vega": NativeAdditionalResult("double", 0.125)},
    )
    csv = render_configured_additional_results(config, (result,))
    assert "cap_01,vega,double,0.125000000000" in csv
    assert "cap_01,instMultiplier,double,1.000000000000" in csv

    from ingot.ore_definitions.npv import NpvReportConfig

    with pytest.raises(ValueError, match="inactive"):
        render_configured_additional_results(NpvReportConfig(additional_results=True), (result,))
    with pytest.raises(ValueError, match="did not request additionalResults"):
        render_configured_additional_results(NpvReportConfig(active=True), (result,))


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
