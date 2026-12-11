from datetime import date
from types import SimpleNamespace

from ingot.adapters.report_inputs.exposure_fx_manifest import _native_additional_results


def test_native_fx_metadata_is_configured_per_trade_and_value_date_is_string(tmp_path):
    engines = tmp_path / "pricing_engines.xml"
    engines.write_text(
        "<PricingEngines>"
        "<Product type='FxForward'><Model>DiscountedCashflows</Model>"
        "<Engine>DiscountingFxForwardEngine</Engine></Product>"
        "<Product type='FxOption'><Model>GarmanKohlhagen</Model>"
        "<Engine>AnalyticEuropeanEngine</Engine></Product>"
        "</PricingEngines>"
    )
    items = (
        SimpleNamespace(
            trade_id="forward", product="FxForward",
            engine="DiscountingFxForwardEngine",
            trade_data={"valueDate": date(2033, 2, 20)},
            instrument_results={}, multiplier=1.0,
        ),
        SimpleNamespace(
            trade_id="option", product="FxOption",
            engine="AnalyticEuropeanEngine", trade_data={},
            instrument_results={}, multiplier=1.0,
        ),
    )

    rows = _native_additional_results(items, engines)

    expected = {
        "forward": ("DiscountingFxForwardEngine", "DiscountedCashflows", "FxForward"),
        "option": ("AnalyticEuropeanEngine", "GarmanKohlhagen", "FxOption"),
    }
    assert {row.trade_id for row in rows} == set(expected)
    for row in rows:
        assert tuple(row.trade_data[key].value for key in (
            "PricingConfigEngine", "PricingConfigModel", "PricingConfigProductType",
        )) == expected[row.trade_id]
    forward = next(row for row in rows if row.trade_id == "forward")
    assert forward.trade_data["valueDate"].result_type == "string"
    assert forward.trade_data["valueDate"].value == "2033-02-20"
