"""Native ORE additional-results row contract, without a native engine run."""
from datetime import date

import pytest

from ingot.reports.additional_results import (
    ADDITIONAL_RESULTS_FILENAME, AdditionalTradeResults, render_additional_results,
)


def _swap(**overrides):
    data = {
        "legType[1]": "Fixed", "legType[2]": "Floating",
        "isPayer[1]": True, "isPayer[2]": False,
        "notionalCurrency[1]": "EUR", "notionalCurrency[2]": "EUR",
        "legNPV[1]": -20.125, "legNPV[2]": 21.25,
        "PV01[1]": 0.1234567, "atmForward": 0.03125,
    }
    data.update(overrides)
    return AdditionalTradeResults("B-SWAP", "Swap", "DiscountingSwapEngine", data, {})


def _fx(**overrides):
    instrument = {
        "fairForwardRate": 1.23456789, "currency[1]": "EUR", "currency[2]": "USD",
        "fxSpot": 1.2, "discountFactor[1]": .98, "discountFactor[2]": .96,
        "legNPV[1]": 120.0, "legNPV[2]": -100.0,
        "currentNotional": 1_000_000.0, "notionalCurrency": "USD",
    }
    instrument.update(overrides)
    return AdditionalTradeResults("A-FX", "FxForward", "DiscountingFxForwardEngine", {
        "soldCurrency": "USD", "boughtCurrency": "EUR",
        "soldAmount": 1_200_000.0, "boughtAmount": 1_000_000.0,
        "valueDate": date(2027, 1, 5), "payDate": date(2027, 1, 5),
        "settlement": "Physical",
    }, instrument, multiplier=-1.0)


def test_ore_header_sorted_trade_then_sorted_source_and_instrument_keys():
    csv = render_additional_results((_swap(), _fx()), precision=12)
    lines = csv.splitlines()
    assert ADDITIONAL_RESULTS_FILENAME == "additional_results.csv"
    assert lines[0] == "#TradeId,ResultId,ResultType,ResultValue"
    assert lines[1] == "A-FX,boughtAmount,double,1000000.000000000000"
    assert "A-FX,payDate,date,2027-01-05" in lines
    assert "A-FX,fairForwardRate,double,1.234567890000" in lines
    assert "A-FX,instMultiplier,double,-1.000000000000" in lines
    assert "B-SWAP,isPayer[1],bool,true" in lines
    assert "B-SWAP,PV01[1],double,0.123456700000" in lines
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


@pytest.mark.parametrize("bad", ["cashFlowResults", "vega", "arbitraryResult"])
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
    with pytest.raises(ValueError, match="must not be empty"):
        _swap(**{"legType[1]": ""})
    with pytest.raises(ValueError, match="cross-currency swap"):
        _swap(**{"notionalCurrency[2]": "USD"})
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
