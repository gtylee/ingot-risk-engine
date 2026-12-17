"""Independent FX option pricing and expected-flow / premium row contracts."""
from datetime import date

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs import market_risk_fx_option_ordinary as ordinary
from ingot.products.fx_option import FxOptionContract


_ENGINE = b'''<PricingEngines><Product type="FxOption">
<Model>GarmanKohlhagen</Model><ModelParameters />
<Engine>AnalyticEuropeanEngine</Engine><EngineParameters>
<Parameter name="SensitivityTemplate">FX_Analytical</Parameter>
</EngineParameters></Product></PricingEngines>'''


def test_fx_pricing_engine_does_not_require_a_forward_neighbour():
    ordinary._verify_engine(_ENGINE)
    with pytest.raises(ValueError, match="requires GarmanKohlhagen"):
        ordinary._verify_engine(_ENGINE.replace(b"AnalyticEuropeanEngine", b"OtherEngine"))
    with pytest.raises(ValueError, match="engine parameters"):
        ordinary._verify_engine(_ENGINE.replace(b"SensitivityTemplate", b"Unsupported"))


def test_expected_flow_and_premium_keep_native_same_leg_identity_and_currency(monkeypatch):
    asof, expiry = date(2026, 1, 5), date(2027, 1, 5)
    dc = ql.Actual365Fixed()
    curves = {"EUR": ql.FlatForward(ql.Date.from_date(asof), .02, dc),
              "USD": ql.FlatForward(ql.Date.from_date(asof), .05, dc)}
    volatility = ql.BlackConstantVol(ql.Date.from_date(asof), ql.TARGET(), .2, dc)
    class Convention:
        spot_days = 0
    monkeypatch.setattr(ordinary, "resolve_fx_spot_convention", lambda *_: Convention())
    trade = FxOptionContract("renamed", expiry, "Put", "EUR", 1e6, "USD", 1.1e6, 1,
        counterparty="source", netting_set="same-cpty", premium_amount=1000,
        premium_currency="EUR", premium_pay_date=expiry)
    npv, (expected, premium) = ordinary._fx_rows(
        trade, asof, "EUR", curves, {("EUR", "USD"): 1.13}, volatility, None)
    assert npv.trade_id == premium.trade_id == expected.trade_id == "renamed"
    assert expected.flow_type == "ExpectedFlow" and premium.flow_type == "Premium"
    assert expected.currency == "USD" and premium.currency == "EUR"
    assert expected.leg_no == premium.leg_no == 0
    assert premium.amount == -1000
    assert npv.npv_base == pytest.approx(expected.present_value_base + premium.present_value_base)


def test_unsupported_fx_option_does_not_block_its_supported_neighbour(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ingot.adapters.report_inputs import market_risk_ordinary_partitions as partitions

    audit = SimpleNamespace(portfolio_trade_types=(("unpriced", "FxOption"), ("renamed", "FxOption")))
    def price(_source, trade_id):
        if trade_id == "unpriced":
            raise ValueError("unsupported exercise")
        return SimpleNamespace(rows=SimpleNamespace(npv=("row",), cashflows=("flow",)))
    monkeypatch.setattr(partitions, "price_ordinary_fx_option_partition", price)
    excluded = {"unpriced": "not linear", "renamed": "not linear"}
    assert partitions.price_ordinary_partitions(tmp_path / "ore.xml", None, None, audit, excluded) == (
        ["row"], ["flow"])
    assert excluded["unpriced"] == "ordinary FX option pricing: unsupported exercise"
