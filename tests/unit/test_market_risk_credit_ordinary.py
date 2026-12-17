"""Ordinary credit valuation and source-defined premium flows."""
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from ingot.adapters.report_inputs.market_risk_credit_ordinary import price_market_risk_ordinary_credit

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def entrypoint(tmp_path):
    examples = tmp_path / "Examples"
    shutil.copytree(FIXTURES / "ore_mpor_predecessor/Examples/Input", examples / "Input")
    folder = examples / "MarketRisk/Input"
    shutil.copytree(FIXTURES / "ore_market_risk_credit", folder)
    return folder / "ore_sensi.xml"


def test_source_credit_ordinary_subset_and_premiums(entrypoint):
    run = lambda ids: price_market_risk_ordinary_credit(entrypoint, trade_ids=ids)
    paired = run(("INDEX_CDS", "CDS"))
    assert not paired.blocked
    assert [n.npv_local for n in paired.npv_rows] == pytest.approx([-7687.966303, 9.556999], abs=1e-6)
    assert [n.notional for n in paired.npv_rows] == [10_000_000, 300_000]
    assert len(paired.cashflow_rows) == 82
    assert paired.cashflow_rows[0].amount == pytest.approx(-15166.6666666667, abs=1e-8)
    assert paired.cashflow_rows[0].accrued_amount == pytest.approx(-7666.6666666667, abs=1e-8)
    assert paired.cashflow_rows[0].present_value == pytest.approx(-15170.2493391525, abs=1e-8)
    assert paired.cashflow_rows[-1].payment_date.isoformat() == "2026-03-20"
    # No sensitivity market is required for this ordinary request, and each row
    # is invariant to a single selected trade versus the complete source file.
    root = ET.parse(entrypoint)
    root.find("./Analytics/Analytic[@type='sensitivity']/Parameter[@name='active']").text = "N"
    root.write(entrypoint)
    for n in paired.npv_rows:
        solo = run((n.trade_id,))
        assert solo.npv_rows == (n,)
        assert solo.cashflow_rows == tuple(f for f in paired.cashflow_rows if f.trade_id == n.trade_id)


def test_invalid_index_engine_fails_only_affected_partition_member(entrypoint):
    p = entrypoint.parent / "pricingengine.xml"
    tree = ET.parse(p)
    tree.find("./Product[@type='IndexCreditDefaultSwap']/EngineParameters/Parameter[@name='Curve']").text = "Index"
    tree.write(p)
    out = price_market_risk_ordinary_credit(entrypoint, trade_ids=("CDS","INDEX_CDS"))
    assert [n.trade_id for n in out.npv_rows] == ["CDS"]
    assert {f.trade_id for f in out.cashflow_rows} == {"CDS"}
    assert "Underlying" in out.blocked["INDEX_CDS"]


def test_cash_index_option_uses_black_clean_annuity_and_front_end_protection(entrypoint):
    out = price_market_risk_ordinary_credit(entrypoint, trade_ids=("INDEX_CDS_OPTION",))
    assert not out.blocked
    assert out.npv_rows[0].npv_local == pytest.approx(1098.606030, abs=1e-6)
    assert out.npv_rows[0].maturity.isoformat() == "2021-09-20"
    assert len(out.cashflow_rows) == 21
    f = out.cashflow_rows[0]
    assert f.payment_date.isoformat() == "2016-09-20"
    assert f.accrual_start.isoformat() == "2016-06-20"
    assert f.notional == 300_000
    assert f.present_value == pytest.approx(-460.8153062658, abs=1e-8)


def test_cash_index_option_different_strike_fails_closed(entrypoint):
    p = entrypoint.parent / "portfolio_parsensi.xml"
    tree = ET.parse(p)
    tree.find("./Trade[@id='INDEX_CDS_OPTION']/IndexCreditDefaultSwapOptionData/Strike").text = "0.0061"
    tree.write(p)
    out = price_market_risk_ordinary_credit(entrypoint, trade_ids=("INDEX_CDS_OPTION",))
    assert not out.npv_rows and not out.cashflow_rows
    assert "coupon-strike" in out.blocked["INDEX_CDS_OPTION"]
