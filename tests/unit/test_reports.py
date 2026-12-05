import csv
from datetime import date
from pathlib import Path

import pytest

from ingot.domain import (
    CompiledCashflow, PricingResult, PricedCashflow, Swap, SwapLeg, TradeValuation,
    ValuationContext,
)
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NPV_COLUMNS, _maturity_time
from ingot.reports.ore_csv import write_reports


def sample_result():
    context = ValuationContext(date(2025, 1, 2), "EUR")
    leg = SwapLeg(True, "EUR", 1_000_000.0, "fixed", date(2025, 1, 2), date(2026, 1, 2),
                  "1Y", "TARGET", "Following", "ModifiedFollowing", "Actual/365", fixed_rate=0.03)
    trade = Swap("S1", "BANK", "NS1", (leg,))
    flow = CompiledCashflow("S1", 0, 1, date(2026, 1, 2), date(2025, 1, 2), date(2026, 1, 2),
                            1.0, 1_000_000.0, -0.03, True, "EUR", 0.97)
    priced = PricedCashflow(flow, -30_000.0, -29_100.0)
    valuation = TradeValuation(
        "S1", -29_100.0, "EUR", -29_100.0, 1_000_000.0, "EUR", 1_000_000.0,
        date(2026, 1, 2),
    )
    return PricingResult(context, (trade,), (priced,), {"S1": -29_100.0}, (valuation,))


def test_native_ore_report_headers_and_calculated_rows(tmp_path):
    write_reports(sample_result(), tmp_path, {"npv": "npv.csv", "cashflow": "flows.csv"})
    with (tmp_path / "npv.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == NPV_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["#TradeId"] == "S1"
    assert rows[0]["NPV"] == rows[0]["NPV(Base)"] == "-29100"
    with (tmp_path / "flows.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == FLOW_COLUMNS
        flows = list(reader)
    assert len(flows) == 1
    assert flows[0]["Amount"] == "-30000.0000"
    assert flows[0]["Type"] == "Swap"
    assert flows[0]["FlowType"] == "Interest"
    assert flows[0]["PresentValue"] == "-29100"
    assert flows[0]["fixingDate"] == "#N/A"
    assert flows[0]["EffectiveFloorVolatility"] == "#N/A"
    assert flows[0]["EffectiveCapVolatility"] == "#N/A"


def test_native_maturity_time_uses_actual_actual_isda():
    assert _maturity_time(date(2016, 2, 5), date(2036, 3, 3)) == pytest.approx(20.07377049180328)


def test_unsupported_report_fails_before_creating_output(tmp_path):
    output = tmp_path / "not-yet-created"
    with pytest.raises(ValueError, match="unsupported report"):
        write_reports(sample_result(), output, {"npv": "npv.csv", "xva": "xva.csv"})
    assert not output.exists()


def test_npv_report_requires_explicit_typed_valuation():
    result = sample_result()
    unvalued = PricingResult(result.context, result.trades, result.cashflows, result.npvs)
    with pytest.raises(ValueError, match="missing typed valuation"):
        write_reports(unvalued, Path("unused"), {"npv": "npv.csv"})


def test_report_path_traversal_rejected_before_writing(tmp_path):
    with pytest.raises(ValueError, match="stay within"):
        write_reports(sample_result(), tmp_path, {"npv": "../escape.csv"})
    assert list(tmp_path.iterdir()) == []
