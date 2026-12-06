from dataclasses import replace
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.reports.market_calibration import (
    MARKET_CALIBRATION_FILENAME, CalibrationHelper, YieldCalibration,
    render_yield_calibration_report,
)
from ingot.adapters.report_inputs.minimal_setup_calibration_market import (
    discount_calibration_from_built_market,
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
    curve = replace(curve, helpers=curve.helpers + (extra,), forward_rates=(.01, .02, .03),
                    forward_index="EUR-EURIBOR-6M")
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
    with pytest.raises(ValueError, match="both index name"):
        replace(_curve(), forward_rates=(.01, .02, .03))
    with pytest.raises(ValueError, match="ambiguous helper"):
        replace(_curve(), helpers=_curve().helpers +
                (CalibrationHelper("OTHER", (date(2016, 8, 5),), .01, 0.0),))
    with pytest.raises(ValueError, match="precision"):
        render_yield_calibration_report((_curve(),), required_curve_ids=("EUR1D",), precision=-1)


def test_built_market_adapter_requires_the_actual_raw_closure_and_reprices_quote():
    from ingot.adapters.minimal_setup_market import build_minimal_setup_eur_closure

    source = Path("/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input")
    closure = build_minimal_setup_eur_closure(source)
    result = discount_calibration_from_built_market(closure, "EUR")
    assert result.curve_id == "EUR1D"
    assert len(result.pillar_dates) == 14
    assert result.pillar_dates[0] == date(2016, 2, 12)
    assert result.pillar_dates[-1] == date(2046, 2, 5)
    assert result.helpers == ()
    assert result.discount_factors[5] == pytest.approx(
        closure.market.discount_curves["EUR"].discount(ql.Date(5, 2, 2017)))
    configured = discount_calibration_from_built_market(
        closure, "EUR",
        report_pillar_dates=(date(2016, 8, 5), date(2017, 2, 5)))
    assert configured.pillar_dates == (date(2016, 8, 5), date(2017, 2, 5))
    with pytest.raises(ValueError, match="actual MinimalSetup EUR raw closure"):
        discount_calibration_from_built_market(closure.market, "EUR")
    altered_provenance = {role: dict(data) for role, data in closure.market.provenance.items()}
    altered_provenance["discount:EUR"]["source_sha256"] = {"ore.xml": "0" * 64}
    altered_market = replace(closure.market, provenance=altered_provenance)
    with pytest.raises(ValueError, match="source-file provenance"):
        discount_calibration_from_built_market(replace(closure, market=altered_market), "EUR")
    altered_values = dict(closure.snapshot.quote_values)
    quote = "ZERO/RATE/EUR/EUR1D/A360/1Y"
    altered_values[quote] += .001
    altered_snapshot = replace(closure.snapshot, quote_values=altered_values,
                               curve_quotes={**closure.snapshot.curve_quotes,
                                             "EUR1D": ((quote, altered_values[quote]),)})
    with pytest.raises(ValueError, match="does not independently reprice"):
        discount_calibration_from_built_market(replace(closure, snapshot=altered_snapshot), "EUR")


def test_helper_report_metadata_rejects_inconsistent_repricing_error():
    helper = CalibrationHelper("DEP/EUR/1Y", (date(2017, 2, 5),), .03, 1e-12,
                               .030000000001)
    with pytest.raises(ValueError, match="repriced quote"):
        replace(helper, calibration_error=.01)


def test_actual_raw_minimal_eur_discount_uses_default_report_dates_and_no_helpers():
    from ingot.adapters.minimal_setup_market import build_minimal_setup_eur_closure

    source = Path("/private/tmp/engine-ore-diag-bf4232/Examples/MinimalSetup/Input")
    closure = build_minimal_setup_eur_closure(source)
    result = discount_calibration_from_built_market(closure, "EUR")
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
