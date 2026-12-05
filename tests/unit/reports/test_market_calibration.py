from dataclasses import replace
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.market_types import BuiltMarket
from ingot.reports.market_calibration import (
    MARKET_CALIBRATION_FILENAME, CalibrationHelper, YieldCalibration,
    discount_calibration_from_built_market, render_yield_calibration_report,
)


def _curve(curve_id="EUR1D"):
    return YieldCalibration(
        curve_id, "EUR", "Actual/360",
        (date(2016, 2, 5), date(2016, 8, 5), date(2017, 2, 6)),
        (0.0, .5, 1.0), (0.01, .02, .03),
        (1.0, .99, .97),
        (CalibrationHelper("DEP/EUR/6M", (date(2016, 8, 5),), .02, 1e-12),
         CalibrationHelper("SWAP/EUR/1Y", (date(2017, 2, 6),), .03, -2e-12)),
    )


def test_exact_native_yield_row_schema_order_types_and_default_precision():
    assert MARKET_CALIBRATION_FILENAME == "todaysmarketcalibration.csv"
    rows = render_yield_calibration_report((_curve(),), required_curve_ids=("EUR1D",)).splitlines()
    assert rows[0] == ("#MarketObjectType,MarketObjectId,ResultId,ResultKey1,"
                       "ResultKey2,ResultKey3,ResultType,ResultValue")
    assert rows[1] == "yieldCurve,EUR1D,dayCounter,,,,string,Actual/360"
    assert rows[2] == "yieldCurve,EUR1D,currency,,,,string,EUR"
    assert rows[3] == "yieldCurve,EUR1D,time,2016-02-05,,,double,0.00000000"
    assert rows[4] == "yieldCurve,EUR1D,zeroRate,2016-02-05,,,double,0.01000000"
    assert rows[5] == "yieldCurve,EUR1D,discountFactor,2016-02-05,,,double,1.00000000"
    assert rows[6] == "yieldCurve,EUR1D,time,2016-08-05,DEP/EUR/6M,,double,0.50000000"
    assert rows[9] == "yieldCurve,EUR1D,mdQuote,2016-08-05,DEP/EUR/6M,,double,0.02000000"
    assert rows[10] == "yieldCurve,EUR1D,calibrationError,2016-08-05,DEP/EUR/6M,,double,0.00000000"


def test_unmatched_helper_rows_and_forward_rate_manifest():
    curve = _curve()
    extra = CalibrationHelper("DEP/EUR/ON", (), .001, 0.0)
    curve = replace(curve, helpers=curve.helpers + (extra,), forward_rates=(.01, .02, .03))
    rows = render_yield_calibration_report((curve,), required_curve_ids=("EUR1D",), precision=10).splitlines()
    assert "yieldCurve,EUR1D,forwardRate,2016-02-05,DEP/EUR/6M,,double,0.0100000000" in rows
    assert rows[-2] == "yieldCurve,EUR1D,mdQuote,no-pillar,DEP/EUR/ON,,double,0.0010000000"
    assert rows[-1] == "yieldCurve,EUR1D,calibrationError,no-pillar,DEP/EUR/ON,,double,0.0000000000"


def test_missing_required_curve_or_calibration_metadata_fails_closed():
    with pytest.raises(ValueError, match="manifest"):
        render_yield_calibration_report((_curve(),), required_curve_ids=("EUR1D", "GBP1D"))
    assert replace(_curve(), helpers=()).helpers == ()  # direct-zero source has no helpers
    with pytest.raises(ValueError, match="pillar vectors"):
        replace(_curve(), discount_factors=(1.0, .99))
    with pytest.raises(ValueError, match="ambiguous helper"):
        replace(_curve(), helpers=_curve().helpers +
                (CalibrationHelper("OTHER", (date(2016, 8, 5),), .01, 0.0),))
    with pytest.raises(ValueError, match="precision"):
        render_yield_calibration_report((_curve(),), required_curve_ids=("EUR1D",), precision=-1)


def test_built_market_adapter_reads_actual_nodes_and_requires_all_quote_helpers():
    start = ql.Date(5, 2, 2016)
    end = ql.Date(5, 2, 2017)
    curve = ql.DiscountCurve([start, end], [1.0, .97], ql.Actual360())
    curve.enableExtrapolation()
    market = BuiltMarket(
        date(2016, 2, 5), "EUR", {"EUR": curve}, {}, {}, {},
        {"discount:EUR": {"curve_id": "Yield/EUR/EUR1D", "quote_ids": ("ZERO/EUR/1Y",)}},
    )
    market = replace(market, provenance={"discount:EUR": {
        "curve_id": "Yield/EUR/EUR1D", "quote_ids": ("ZERO/EUR/1Y",),
        "recipe": "direct-zero"}})
    result = discount_calibration_from_built_market(
        market, "EUR", (), selected_quotes={"ZERO/EUR/1Y": .03})
    assert result.curve_id == "EUR1D"
    assert len(result.pillar_dates) == 14
    assert result.pillar_dates[0] == date(2016, 2, 12)
    assert result.pillar_dates[-1] == date(2046, 2, 5)
    assert result.helpers == ()
    assert result.discount_factors[5] == pytest.approx(.97)
    configured = discount_calibration_from_built_market(
        market, "EUR", (), selected_quotes={"ZERO/EUR/1Y": .03},
        report_pillar_dates=(date(2016, 8, 5), date(2017, 2, 5)))
    assert configured.pillar_dates == (date(2016, 8, 5), date(2017, 2, 5))
    with pytest.raises(ValueError, match="provenance quote IDs"):
        discount_calibration_from_built_market(market, "EUR", (), selected_quotes={})
    with pytest.raises(ValueError, match="no rate-helper rows"):
        discount_calibration_from_built_market(
            market, "EUR", (CalibrationHelper("ZERO/EUR/1Y", (), .03, 0.0),),
            selected_quotes={"ZERO/EUR/1Y": .03})


def test_helper_quote_binding_uses_actual_selected_quote_and_repricing_error():
    market = BuiltMarket(
        date(2016, 2, 5), "EUR", {"EUR": ql.DiscountCurve(
            [ql.Date(5, 2, 2016), ql.Date(5, 2, 2017)], [1.0, .97], ql.Actual360())},
        {}, {}, {}, {"discount:EUR": {"curve_id": "Yield/EUR/EUR1D",
                                        "quote_ids": ("DEP/EUR/1Y",), "recipe": "helper"}},
    )
    helper = CalibrationHelper("DEP/EUR/1Y", (date(2017, 2, 5),), .03, 1e-12,
                               .030000000001)
    result = discount_calibration_from_built_market(
        market, "EUR", (helper,), selected_quotes={"DEP/EUR/1Y": .03})
    assert result.pillar_dates == (date(2017, 2, 5),)
    with pytest.raises(ValueError, match="source quotes"):
        discount_calibration_from_built_market(
            market, "EUR", (helper,), selected_quotes={"DEP/EUR/1Y": .031})
    with pytest.raises(ValueError, match="repriced quote"):
        replace(helper, calibration_error=.01)


def test_actual_raw_minimal_eur_discount_uses_default_report_dates_and_no_helpers():
    from ingot.market.minimal_setup import build_minimal_setup_eur_closure

    source = Path("/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input")
    closure = build_minimal_setup_eur_closure(source)
    result = discount_calibration_from_built_market(
        closure.market, "EUR", (), selected_quotes={
            key: closure.snapshot.quote_values[key]
            for key in closure.market.provenance["discount:EUR"]["quote_ids"]})
    assert result.curve_id == "EUR1D"
    assert result.helpers == ()
    assert len(result.pillar_dates) == 14
    assert result.pillar_dates[:2] == (date(2016, 2, 12), date(2016, 2, 19))
    lines = render_yield_calibration_report((result,), required_curve_ids=("EUR1D",)).splitlines()
    assert len(lines) == 1 + 2 + 14 * 3
    assert not any(",mdQuote," in line or ",calibrationError," in line for line in lines)


def test_original_minimal_curves_request_keeps_ore_default_calibration_enabled():
    root = ET.parse(Path(
        "/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input/ore.xml")).getroot()
    curves = root.find("./Analytics/Analytic[@type='curves']")
    assert curves is not None
    values = {item.get("name"): item.text for item in curves.findall("Parameter")}
    assert values["active"] == "Y"
    assert values["outputFileName"] == "curves.csv"
    assert "outputTodaysMarketCalibration" not in values
