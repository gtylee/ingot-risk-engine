
from tests.fixtures.test_source_roots import NATIVE_ROOT, RECORDED_EXAMPLES
import csv
from io import StringIO
from pathlib import Path

import pytest

from ingot.adapters.report_inputs.market_risk_sensitivity import build_market_risk_sensitivity_report
from ingot.adapters.risk_inputs.market_risk_scope import reprice_market_risk_node_scope
from ingot.reports.market_risk_sensitivity import render_market_risk_sensitivity_report


PINNED = NATIVE_ROOT / 'Examples/MarketRisk/Input/ore_sensi.xml'
NATIVE = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"


def _rows(content: str):
    return list(csv.DictReader(StringIO(content)))


@pytest.mark.skipif(not PINNED.exists() or not NATIVE.exists(),
                    reason="pinned MarketRisk source or saved sensitivity evidence unavailable")
def test_market_risk_report_publishes_typed_rows_and_explicit_coverage():
    valuation = reprice_market_risk_node_scope(PINNED)
    report = build_market_risk_sensitivity_report(valuation)
    artifacts = render_market_risk_sensitivity_report(report)
    files = artifacts.files

    assert set(files) == {"sensitivity.csv", "sensitivity_coverage.csv"}
    rows = _rows(files["sensitivity.csv"])
    assert len(rows) == len(valuation.pricing.result.factors) + len(valuation.pricing.result.crosses)
    assert len(rows) == 153
    assert all(row["#TradeId"] == "FXFWD_EURUSD_10Y" for row in rows)
    assert sum(bool(row["Factor_2"]) for row in rows) == 120
    assert sum(not row["Factor_2"] for row in rows) == 33
    fx_row = next(row for row in rows if row["Factor_1"] == "FXSpot/USDEUR/0/spot")
    assert float(fx_row["ShiftSize_1"]) == pytest.approx(0.01)

    native_path = RECORDED_EXAMPLES / "MarketRisk/ExpectedOutput/Sensi/sensitivity.csv"
    with native_path.open(newline="", encoding="utf-8-sig") as stream:
        native_rows = [row for row in csv.DictReader(stream)
                       if row["#TradeId"] == "FXFWD_EURUSD_10Y"]
    assert len(native_rows) == 6
    report_by_key = {(row["Factor_1"], row["Factor_2"]): row for row in rows}
    native_by_key = {(row["Factor_1"], row["Factor_2"]): row for row in native_rows}
    assert set(native_by_key).issubset(report_by_key)
    expected_delta_residuals = {
        ("DiscountCurve/EUR/11/10Y", ""): 3.15586816,
        ("DiscountCurve/EUR/12/15Y", ""): -3.14748712,
        ("DiscountCurve/USD/11/10Y", ""): -2.56965915,
        ("DiscountCurve/USD/12/15Y", ""): 2.56134388,
        ("FXSpot/USDEUR/0/spot", ""): 0.06729285,
    }
    for key, source_row in native_by_key.items():
        result_row = report_by_key[key]
        assert float(result_row["Base NPV"]) == pytest.approx(179361.4055739356, abs=1e-8)
        assert float(source_row["Base NPV"]) == pytest.approx(179362.44)
        if key[1]:
            assert result_row["Delta"] == "#N/A"
            assert float(result_row["Gamma"]) - float(source_row["Gamma"]) == pytest.approx(
                -0.00053622, abs=0.001)
        else:
            assert float(result_row["Delta"]) - float(source_row["Delta"]) == pytest.approx(
                expected_delta_residuals[key], abs=0.01)

    coverage = _rows(files["sensitivity_coverage.csv"])
    trade_rows = [row for row in coverage if row["#Category"] == "trade"]
    assert len(trade_rows) == 24
    assert sum(row["Status"] == "computed" for row in trade_rows) == 1
    assert sum(row["Status"] == "unsupported" for row in trade_rows) == 23
    identifiers = {row["Identifier"] for row in coverage}
    assert "DiscountCurves/ccy=EUR/control=ParConversion" in identifiers
    assert "DiscountCurves/ccy=USD/control=ParConversion" in identifiers
    assert "CrossGammaFilter/pair=IndexCurve/EUR,IndexCurve/EUR" in identifiers
    deferred_controls = {(row["Identifier"], row["Detail"]) for row in coverage
                         if row["#Category"] == "sensitivity_control"}
    assert any(name == "parSensitivity" and "Y" in detail for name, detail in deferred_controls)
    assert any(name == "recalibrateModels" and "Y" in detail for name, detail in deferred_controls)
    assert any(row["Identifier"] == "sensitivityOutputFile" and row["Status"] == "partial"
               for row in coverage)
    assert any(row["Identifier"] == "sensitivity/parsensitivity.csv"
               and row["Status"] == "deferred" for row in coverage)
    assert any(row["Identifier"] == "sensitivity/jacobi_inverse.csv"
               and row["Status"] == "deferred" for row in coverage)
