from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs.market_risk_special_rates_ordinary import (
    OrdinarySpecialRateError, _terms, _value, ordinary_special_rate_family,
)
from ingot.cashflows.bma import bma_coupon_last_fixing
from ingot.market_types import BuiltMarket


def _ois(*, gearing="1e-16", arrears="false", trade_id="RENAMED", notional="271930"):
    return ET.fromstring(f"""
    <Trade id="{trade_id}">
      <TradeType>Swap</TradeType>
      <Envelope><CounterParty>OTHER</CounterParty><NettingSetId>NET</NettingSetId></Envelope>
      <SwapData><LegData>
        <LegType>Floating</LegType><Payer>false</Payer><Currency>GBP</Currency>
        <Notionals><Notional>{notional}</Notional></Notionals>
        <DayCounter>A365</DayCounter><PaymentConvention>F</PaymentConvention>
        <FloatingLegData><Index>GBP-SONIA</Index><Spreads><Spread>0.0001</Spread></Spreads>
          <IsInArrears>{arrears}</IsInArrears><FixingDays>0</FixingDays>
          <Gearings><Gearing>{gearing}</Gearing></Gearings>
        </FloatingLegData>
        <ScheduleData><Rules><StartDate>20250204</StartDate><EndDate>20270204</EndDate>
          <Tenor>1Y</Tenor><Calendar>GBP</Calendar><Convention>F</Convention><TermConvention>F</TermConvention>
          <Rule>Forward</Rule><EndOfMonth /></Rules></ScheduleData>
      </LegData></SwapData>
    </Trade>""")


@pytest.mark.parametrize("gearing", ("1e-16", "0.37", "-0.21"))
def test_advance_ois_keeps_gearing_in_economics_and_native_fixing_display(gearing):
    asof = date(2024, 1, 2)
    qday = ql.Date.from_date(asof)
    clock = ql.Actual365Fixed()
    projection = ql.FlatForward(qday, .041, clock)
    discount = ql.FlatForward(qday, .027, clock)
    market = BuiltMarket(asof, "GBP", {"GBP": discount}, {"GBP-SONIA": projection}, {}, {}, {})
    source = _ois(gearing=gearing)
    assert ordinary_special_rate_family(source) == "advance OIS"
    terms = _terms(source, "advance OIS", asof)
    npv, flows = _value(terms, market, SimpleNamespace(use_at_par_coupons_trades=True), None)
    assert len(flows) == 2 and all(row.flow_type == "InterestProjected" for row in flows)
    start, end = ql.Date(4, 2, 2024), ql.Date(4, 2, 2025)
    start = ql.UnitedKingdom().adjust(start, ql.Preceding)
    unscaled_fixing = (projection.discount(start) / projection.discount(end) - 1) / clock.yearFraction(start, end)
    assert flows[0].coupon == float(gearing) * unscaled_fixing + .0001
    assert flows[0].fixing_value == (flows[0].coupon - .0001) / float(gearing)
    assert flows[0].present_value == flows[0].amount * discount.discount(ql.Date.from_date(flows[0].payment_date))
    assert npv.npv_local == pytest.approx(sum(row.present_value for row in flows))
    assert (npv.trade_id, npv.counterparty, npv.netting_set, npv.notional) == (
        "RENAMED", "OTHER", "NET", 271930)


@pytest.mark.parametrize("gearing", ("0", "1e-32"))
def test_zero_equivalent_ois_is_not_reported_as_a_projected_floating_coupon(gearing):
    with pytest.raises(OrdinarySpecialRateError, match="different native fixed-coupon"):
        _terms(_ois(gearing=gearing), "advance OIS", date(2024, 1, 2))


def test_special_rates_do_not_claim_arrears_or_trade_actions():
    asof = date(2024, 1, 2)
    with pytest.raises(OrdinarySpecialRateError, match="advance-compounded"):
        _terms(_ois(arrears="true"), "advance OIS", asof)
    trade = _ois()
    ET.SubElement(trade, "TradeActions")
    with pytest.raises(OrdinarySpecialRateError, match="plain SwapData"):
        _terms(trade, "advance OIS", asof)


def test_bma_uses_last_observation_not_the_terminal_schedule_boundary():
    bma = ql.BMAIndex()
    assert bma_coupon_last_fixing(bma, ql.Date(9, 2, 2016), ql.Date(9, 5, 2016)) == date(2016, 5, 4)


def test_wrong_bma_recipe_is_a_local_blocker_not_a_fabricated_projection(tmp_path, monkeypatch):
    from ingot.adapters.report_inputs import market_risk_special_rates_ordinary as prices

    day = date(2024, 1, 2)
    qday = ql.Date.from_date(day)
    curve = ql.FlatForward(qday, .03, ql.Actual365Fixed())
    source = tmp_path / "curves.xml"
    source.write_text(
        "<CurveConfiguration><YieldCurves><YieldCurve><CurveId>decoy</CurveId>"
        "<Segments><Simple><Type>OIS</Type></Simple></Segments>"
        "</YieldCurve></YieldCurves></CurveConfiguration>"
    )
    role = SimpleNamespace(objects={
        "DiscountingCurves": SimpleNamespace(values={"GBP": "Yield/GBP/valid"}),
        "IndexForwardingCurves": SimpleNamespace(values={
            "GBP-SONIA": "Yield/GBP/valid", "USD-SIFMA": "Yield/USD/decoy"}),
        "FxSpots": SimpleNamespace(values={}),
    })
    selected = SimpleNamespace(curves={
        "Yield/GBP/valid": curve, "Yield/USD/decoy": curve}, blockers={}, spots={})
    monkeypatch.setattr(prices, "resolve_pricing_configuration", lambda *args: role)
    monkeypatch.setattr(prices, "build_selected_exposure_market", lambda *args, **kwargs: selected)
    monkeypatch.setattr(prices, "fixing_policy_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(prices, "resolve_curve_specs", lambda *args: {
        "valid": SimpleNamespace(index_overrides={})})
    request = SimpleNamespace(
        context=SimpleNamespace(asof=day, base_currency="GBP"), market_config_file=source,
        market_configuration="pricing_source", source_files={}, curve_config_file=source,
        conventions_file=source, fixing_data_file=source,
    )
    market, blockers = prices._market(
        request, SimpleNamespace(currencies={"GBP"}, indexes={"GBP-SONIA", "USD-SIFMA"}, pairs=set()),
        SimpleNamespace(fixings={}),
    )
    assert market.forwarding_curves["GBP-SONIA"] is curve
    assert "USD-SIFMA" not in market.forwarding_curves
    assert blockers == {"USD-SIFMA": "pricing BMA index does not select a represented BMA basis curve"}
