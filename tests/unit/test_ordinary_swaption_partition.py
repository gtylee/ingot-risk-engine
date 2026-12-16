from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.report_inputs import market_risk_ordinary_partitions as partitions
from ingot.adapters.report_inputs import market_risk_ordinary_swaption as adapter
from ingot.errors import UnsupportedInputError


@pytest.mark.parametrize("field", ("Gearing", "Caps", "IsInArrears", "FixingDays"))
def test_uninterpreted_floating_terms_fail_closed(field):
    p = Path(__file__).resolve().parents[1] / "fixtures/ore_market_risk_credit/portfolio_parsensi.xml"
    trade = next(n for n in ET.parse(p).getroot().findall("Trade")
                 if n.findtext("TradeType") == "Swaption")
    trade.set("id", "arbitrary-identifier")
    adapter._validate_unextended_terms(trade)
    ET.SubElement(trade.find("./SwaptionData/LegData/FloatingLegData"), field).text = "2"
    with pytest.raises(UnsupportedInputError, match="FloatingLegData"):
        adapter._validate_unextended_terms(trade)


def test_ordinary_partition_isolated_failure_does_not_suppress_supported_rows(monkeypatch):
    def route(_source, *, trade_id):
        if trade_id == "bad":
            raise UnsupportedInputError("one unsupported shape")
        return SimpleNamespace(npv_rows=(trade_id,), cashflow_rows=(trade_id + " flow",))

    monkeypatch.setattr(partitions, "price_market_risk_ordinary_swaption", route)
    audit = SimpleNamespace(portfolio_trade_types=(
        ("bad", "Swaption"), ("renamed", "Swaption"), ("neighbor", "UnsupportedFixtureProduct")))
    excluded = dict.fromkeys(("bad", "renamed", "neighbor"), "deferred")
    assert partitions.price_ordinary_partitions(None, None, None, audit, excluded) == (
        ["renamed"], ["renamed flow"])
    assert "unsupported shape" in excluded["bad"]


def test_global_quantlib_state_is_restored_on_pricing_failure(monkeypatch):
    before = ql.Settings.instance().evaluationDate
    mode = bool(ql.IborCoupon.usingAtParCoupons())

    def fail(*_a, **_k):
        ql.Settings.instance().evaluationDate = ql.Date(5, 2, 2016)
        raise UnsupportedInputError("test failure")

    monkeypatch.setattr(adapter, "_price_market_risk_ordinary_swaption", fail)
    with pytest.raises(UnsupportedInputError, match="test failure"):
        adapter.price_market_risk_ordinary_swaption("unused")
    assert ql.Settings.instance().evaluationDate == before
    assert bool(ql.IborCoupon.usingAtParCoupons()) == mode
