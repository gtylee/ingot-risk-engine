"""Explicit named-index DCF uses dated projection and payment discount roles."""
from dataclasses import replace
from datetime import date, timedelta
from math import exp
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_trade_input import _parse_leg, _use_at_par_coupons_trades
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.conventions.daycounts import year_fraction
from ingot.market import (CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD,
                          compile_cashflow_specs, evaluate_cashflows)
from ingot.pricing import price

RAW = Path(__file__).resolve().parents[2] / "tests/fixtures/scenario_eur_swap/Input/ore.xml"


def _qld(value):
    import QuantLib as ql
    return ql.Date(value.day, value.month, value.year)


def _raw():
    request = read_request(RAW)
    market = build_source_bound_market(request, load_market_snapshot(request))
    return request, market, compile_cashflow_specs(request)


def _pv(request, market, specs, mode):
    flows = evaluate_cashflows(request, specs, market, projection_mode=mode)
    return price(request.context, request.portfolio, flows, market).valuations[0].npv_local, flows


class ShiftedCurve:
    def __init__(self, source, shift):
        self.source, self.shift = source, shift
    def discount(self, value):
        time = self.source.dayCounter().yearFraction(self.source.referenceDate(), value)
        return self.source.discount(value) * exp(-self.shift * time)


def test_named_index_raw_value_and_legacy_contractual_value_are_distinct():
    request, market, specs = _raw()
    old, old_flows = _pv(request, market, specs, CONTRACTUAL_PERIOD_FORWARD)
    named, named_flows = _pv(request, market, specs, NAMED_INDEX_FORWARD)
    assert old == pytest.approx(9048.993867165575, abs=1e-9)
    assert named == pytest.approx(9050.127674660887, abs=1e-9)
    assert len(old_flows) == len(named_flows) == 17
    future = next(flow for flow in named_flows if flow.fixing_date and flow.fixing_date > request.context.asof)
    assert future.index_value_date is not None and future.index_maturity_date is not None
    assert future.index_accrual == pytest.approx(year_fraction("ACT/360", future.index_value_date,
                                                               future.index_maturity_date), abs=1e-14)
    source = market.forwarding_curves["EUR-EURIBOR-6M"]
    expected = (source.discount(_qld(future.index_value_date)) /
                source.discount(_qld(future.index_maturity_date)) - 1) / future.index_accrual
    assert future.fixing_value == pytest.approx(expected, abs=1e-14)
    assert future.coupon == pytest.approx(expected + .001, abs=1e-14)
    assert future.discount_factor == pytest.approx(
        market.discount_curves["EUR"].discount(_qld(future.pay_date)), abs=1e-14)
    with pytest.raises(ValueError, match="projection_mode"):
        evaluate_cashflows(request, specs, market, projection_mode="guess")


def test_default_and_engine_route_use_ore_at_par_coupons(monkeypatch):
    from ingot import engine

    request, market, specs = _raw()
    default_flows = evaluate_cashflows(request, specs, market)
    at_par_flows = evaluate_cashflows(request, specs, market,
                                      projection_mode=CONTRACTUAL_PERIOD_FORWARD)
    assert default_flows == at_par_flows
    monkeypatch.setattr(engine, "write_setup_formatted_reports",
                        lambda *args, **kwargs: None)
    result = engine.run(RAW)
    assert result.valuations[0].npv_local == pytest.approx(9048.993867165575, abs=1e-9)


def test_ore_trade_coupon_setting_selects_indexed_only_when_explicit(tmp_path):
    setup = ET.fromstring("<Setup/>")
    assert _use_at_par_coupons_trades(setup) is True
    setup = ET.fromstring("<Setup><Parameter name='useAtParCouponsTrades'>N</Parameter></Setup>")
    assert _use_at_par_coupons_trades(setup) is False
    setup = ET.fromstring("<Setup><Parameter name='useAtParCouponsTrades'>Y</Parameter></Setup>")
    assert _use_at_par_coupons_trades(setup) is True
    setup = ET.fromstring("<Setup><Parameter name='useAtParCouponsTrades'>maybe</Parameter></Setup>")
    with pytest.raises(ValueError, match="useAtParCouponsTrades"):
        _use_at_par_coupons_trades(setup)


@pytest.mark.parametrize("token, expected", [
    ("Y", CONTRACTUAL_PERIOD_FORWARD), ("YES", CONTRACTUAL_PERIOD_FORWARD),
    ("TRUE", CONTRACTUAL_PERIOD_FORWARD), ("True", CONTRACTUAL_PERIOD_FORWARD),
    ("true", CONTRACTUAL_PERIOD_FORWARD), ("1", CONTRACTUAL_PERIOD_FORWARD),
    ("N", NAMED_INDEX_FORWARD), ("NO", NAMED_INDEX_FORWARD),
    ("FALSE", NAMED_INDEX_FORWARD), ("False", NAMED_INDEX_FORWARD),
    ("false", NAMED_INDEX_FORWARD), ("0", NAMED_INDEX_FORWARD),
])
def test_ore_boolean_tokens_match_pinned_parser(tmp_path, token, expected):
    setup = ET.fromstring(
        f"<Setup><Parameter name='useAtParCouponsTrades'>{token}</Parameter></Setup>")
    assert _use_at_par_coupons_trades(setup) == (expected == CONTRACTUAL_PERIOD_FORWARD)


@pytest.mark.parametrize("token", ["TrUe", "Yes", "NOPE", "y", "n", ""])
def test_ore_boolean_tokens_reject_unrecognized_spellings(tmp_path, token):
    setup = ET.fromstring(
        f"<Setup><Parameter name='useAtParCouponsTrades'>{token}</Parameter></Setup>")
    with pytest.raises(ValueError, match="useAtParCouponsTrades"):
        _use_at_par_coupons_trades(setup)


def test_engine_uses_coupon_mode_resolved_from_raw_request(tmp_path, monkeypatch):
    import shutil
    from ingot import engine

    input_dir = tmp_path / "Input"
    shutil.copytree(RAW.parent, input_dir)
    ore = input_dir / "ore.xml"
    ore.write_text(ore.read_text().replace(
        "</Setup>", "<Parameter name='useAtParCouponsTrades'>N</Parameter></Setup>"))
    request = read_request(ore)
    assert request.use_at_par_coupons_trades is False

    monkeypatch.setattr(engine, "write_setup_formatted_reports",
                        lambda *args, **kwargs: None)
    result = engine.run(ore)
    assert result.valuations[0].npv_local == pytest.approx(9050.127674660887, abs=1e-9)


def test_at_par_stub_agrees_with_quantlib_coupon():
    import QuantLib as ql

    request, market, specs = _raw()
    flow = next(row for row in evaluate_cashflows(request, specs, market)
                if row.index_value_date is not None
                and row.index_maturity_date != row.accrual_end)
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_mode = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = _qld(request.context.asof)
        ql.IborCoupon.createAtParCoupons()
        index = ql.Euribor6M(ql.YieldTermStructureHandle(
            market.forwarding_curves["EUR-EURIBOR-6M"]))
        coupon = ql.IborCoupon(_qld(flow.pay_date), flow.notional,
                               _qld(flow.accrual_start), _qld(flow.accrual_end),
                               index.fixingDays(), index, 1.0, .001,
                               dayCounter=ql.Actual360())
        ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
        assert flow.fixing_value == pytest.approx(coupon.indexFixing(), abs=1e-14)
        assert flow.notional * flow.accrual * flow.coupon == pytest.approx(coupon.amount(), abs=1e-10)
    finally:
        settings.evaluationDate = previous_date
        if previous_mode:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def test_default_fails_closed_on_unsupported_named_index():
    request, market, specs = _raw()
    floating = next(spec for spec in specs if spec.index is not None)
    unsupported = replace(floating, index="EUR-EURIBOR-1M")
    named_market = replace(market, forwarding_curves={
        **market.forwarding_curves,
        "EUR-EURIBOR-1M": market.forwarding_curves["EUR-EURIBOR-6M"],
    })
    with pytest.raises(UnsupportedInputError, match="named-index coupon is unsupported"):
        evaluate_cashflows(request, (unsupported,), named_market,
                           projection_mode=NAMED_INDEX_FORWARD)


def test_six_raw_swap_cases_keep_261_dated_flows():
    root = Path(__file__).resolve().parents[1] / "fixtures"
    cases = {
        "minimal_eur_swap": 60,
        "eur_ois_bootstrap": 60,
        "validation/swap_2y_payer": 6,
        "validation/swap_5y_receiver_spread": 15,
        "validation/swap_10y_payer_spread": 30,
        "validation/swap_30y_receiver": 90,
    }
    total = 0
    for name, expected_rows in cases.items():
        request = read_request(root / name / "Input/ore.xml")
        market = build_source_bound_market(request, load_market_snapshot(request))
        flows = evaluate_cashflows(request, compile_cashflow_specs(request), market)
        result = price(request.context, request.portfolio, flows, market)
        assert len(flows) == expected_rows, name
        assert len(result.valuations) == 1, name
        total += len(flows)
    assert total == 261


def test_discount_and_projection_shocks_are_independent():
    request, market, specs = _raw()
    base, base_flows = _pv(request, market, specs, NAMED_INDEX_FORWARD)
    discount_market = replace(market, discount_curves={"EUR": ShiftedCurve(market.discount_curves["EUR"], .01)})
    projection_market = replace(market, forwarding_curves={"EUR-EURIBOR-6M": ShiftedCurve(market.forwarding_curves["EUR-EURIBOR-6M"], .01)})
    discounted, discount_flows = _pv(request, discount_market, specs, NAMED_INDEX_FORWARD)
    projected, projection_flows = _pv(request, projection_market, specs, NAMED_INDEX_FORWARD)
    assert discounted != pytest.approx(base, abs=1e-5)
    assert projected != pytest.approx(base, abs=1e-5)
    assert [flow.coupon for flow in discount_flows] == [flow.coupon for flow in base_flows]
    assert [flow.discount_factor for flow in projection_flows] == [flow.discount_factor for flow in base_flows]
    assert any(a.fixing_value != b.fixing_value for a, b in zip(base_flows, projection_flows)
               if a.fixing_date and a.fixing_date > request.context.asof)
    assert all(a.fixing_value == b.fixing_value for a, b in zip(base_flows, projection_flows)
               if a.fixing_date and a.fixing_date <= request.context.asof)


def test_stub_coupon_and_delayed_payment_keep_index_and_coupon_dates_separate():
    request, market, specs = _raw()
    floating = next(spec for spec in specs if spec.fixing_date and spec.fixing_date > request.context.asof)
    stub_end = floating.accrual_start + timedelta(days=92)
    pay = stub_end + timedelta(days=3)
    stub = replace(floating, accrual_end=stub_end, pay_date=pay,
                   accrual=year_fraction("ACT/360", floating.accrual_start, stub_end))
    evaluated = evaluate_cashflows(request, (stub,), market, projection_mode=NAMED_INDEX_FORWARD)
    assert len(evaluated) == 1
    flow = evaluated[0]
    assert flow.index_maturity_date == floating.index_maturity_date != stub.accrual_end
    assert flow.index_accrual == floating.index_accrual != stub.accrual
    assert flow.pay_date == pay
    assert flow.discount_factor == pytest.approx(market.discount_curves["EUR"].discount(_qld(pay)), abs=1e-14)
    expected_amount = stub.notional * stub.accrual * (flow.fixing_value + stub.spread)
    actual_amount = (-1 if stub.payer else 1) * flow.notional * flow.accrual * flow.coupon
    assert actual_amount == pytest.approx((-1 if stub.payer else 1) * expected_amount, abs=1e-9)


def test_seasoned_history_missing_fixing_and_settled_exclusion():
    request, market, specs = _raw()
    active = next(spec for spec in specs if spec.fixing_date and spec.fixing_date < request.context.asof)
    flows = evaluate_cashflows(request, (active,), market, projection_mode=NAMED_INDEX_FORWARD)
    assert flows[0].fixing_value == .018
    missing = replace(market, fixings={key: value for key, value in market.fixings.items()
                                      if key != (active.index, active.fixing_date)})
    with pytest.raises(ValueError, match="missing historical"):
        evaluate_cashflows(request, (active,), missing, projection_mode=NAMED_INDEX_FORWARD)
    settled = replace(active, pay_date=request.context.asof)
    assert evaluate_cashflows(request, (settled,), market, projection_mode=NAMED_INDEX_FORWARD) == ()
    assert len(evaluate_cashflows(request, (settled,), market,
                                  projection_mode=CONTRACTUAL_PERIOD_FORWARD)) == 1


@pytest.mark.parametrize("mutate", [
    lambda leg: ET.SubElement(leg, "PaymentLag").__setattr__("text", "3D"),
    lambda leg: leg.find("./ScheduleData/Rules/EndOfMonth").__setattr__("text", "true"),
    lambda leg: ET.SubElement(leg.find("./ScheduleData/Rules"), "FirstDate").__setattr__("text", "20260101"),
])
def test_raw_unrepresented_schedule_terms_remain_rejected(mutate):
    root = ET.parse(RAW.parent / "portfolio_swap.xml").getroot()
    leg = root.find("./Trade/SwapData/LegData")
    mutate(leg)
    with pytest.raises(UnsupportedInputError):
        _parse_leg(leg)


def test_explicit_raw_ibor_quotes_build_separate_projection_and_reprice_helpers():
    from ingot.market import build_raw_named_index_market

    request, market, specs = _raw()
    quote_file = RAW.parent / "ibor_projection_20260105.txt"
    quote_specs = (("MM/RATE/EUR/2D/6M", "deposit", "6M"),
                   ("FRA/RATE/EUR/6M/12M", "fra", "6x12"),
                   ("IR_SWAP/RATE/EUR/2D/6M/2Y", "swap", "2Y"),
                   ("IR_SWAP/RATE/EUR/2D/6M/7Y", "swap", "7Y"))
    dual, snapshot = build_raw_named_index_market(
        market, "EUR-EURIBOR-6M", quote_file, quote_specs,
        projection_curve_id="EUR6M-PROJECTION")
    assert dual.discount_curves["EUR"] is market.discount_curves["EUR"]
    assert dual.forwarding_curves["EUR-EURIBOR-6M"] is not dual.discount_curves["EUR"]
    assert dual.provenance["forward:EUR-EURIBOR-6M"]["curve_id"] == "EUR6M-PROJECTION"
    assert max(abs(row["residual"]) for row in snapshot["diagnostics"]) <= 1e-10
    value, flows = _pv(request, dual, specs, NAMED_INDEX_FORWARD)
    assert value == pytest.approx(15704.001155057997, abs=1e-7)
    assert any(flow.fixing_date and flow.fixing_date > request.context.asof
               for flow in flows)
    with pytest.raises(ValueError, match="distinct"):
        build_raw_named_index_market(market, "EUR-EURIBOR-6M", quote_file,
                                     quote_specs, projection_curve_id="EUR6M")
    with pytest.raises(ValueError, match="exactly match"):
        build_raw_named_index_market(market, "EUR-EURIBOR-6M", quote_file,
                                     quote_specs[:-1], projection_curve_id="EUR6M-PROJECTION")


@pytest.mark.parametrize("quote_id,kind,tenor,match", [
    ("MM/RATE/EUR/2D/6M", "deposit", "3M", "deposit quote"),
    ("MM/RATE/EUR/1D/6M", "deposit", "6M", "deposit quote"),
    ("FRA/RATE/EUR/6M/12M", "fra", "3x9", "FRA quote"),
    ("FRA/RATE/EUR/6M/13M", "fra", "6x13", "FRA quote"),
    ("IR_SWAP/RATE/EUR/2D/6M/2Y", "swap", "3Y", "swap quote"),
    ("IR_SWAP/RATE/EUR/1D/6M/2Y", "swap", "2Y", "swap quote"),
    ("IR_SWAP/RATE/EUR/2D/3M/2Y", "swap", "2Y", "swap quote"),
])
def test_raw_quote_id_cannot_disagree_with_helper_economics(quote_id, kind, tenor, match):
    from ingot.market.raw_projection import _validate_quote_economics
    with pytest.raises(ValueError, match=match):
        _validate_quote_economics(quote_id, kind, tenor, "EUR", 6, 2)


@pytest.mark.parametrize("coupon_fixing_days", [0, 4])
def test_at_par_coupon_forecast_uses_independent_lag_and_index_daycount(coupon_fixing_days):
    """A coupon lag may differ from its index convention; payment accrual remains separate."""
    import QuantLib as ql

    request, market, _ = _raw()
    trade = request.portfolio[0]
    leg = next(leg for leg in trade.legs if leg.leg_type == "float")
    altered = replace(leg, fixing_days=coupon_fixing_days, fixing_days_explicit=True,
                      day_count="ACT/365F")
    request = replace(request, portfolio=(replace(trade, legs=tuple(
        altered if item is leg else item for item in trade.legs)),))
    specs = compile_cashflow_specs(request, index_overrides=market.index_overrides)
    spec = next(row for row in specs if row.index is not None
                and row.fixing_date > request.context.asof)
    flow, = evaluate_cashflows(request, (spec,), market)
    curve = market.forwarding_curves[spec.index]
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    previous_mode = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = _qld(request.context.asof)
        ql.IborCoupon.createAtParCoupons()
        index = ql.Euribor6M(ql.YieldTermStructureHandle(curve))
        assert index.fixingDays() != coupon_fixing_days
        coupon = ql.IborCoupon(_qld(spec.pay_date), spec.notional,
            _qld(spec.accrual_start), _qld(spec.accrual_end),
            coupon_fixing_days, index, 1.0, spec.spread,
            dayCounter=ql.Actual365Fixed())
        ql.setCouponPricer(ql.Leg([coupon]), ql.BlackIborCouponPricer())
        assert coupon.fixingDate() == _qld(spec.fixing_date)
        assert flow.fixing_value == pytest.approx(coupon.indexFixing(), abs=1e-14, rel=0)
        assert flow.notional * flow.accrual * flow.coupon == pytest.approx(
            coupon.amount(), abs=1e-10, rel=0)
        legacy = (curve.discount(_qld(spec.accrual_start)) /
                  curve.discount(_qld(spec.accrual_end)) - 1.) / spec.accrual
        assert abs(flow.fixing_value - legacy) > 1e-8
    finally:
        settings.evaluationDate = previous_date
        (ql.IborCoupon.createAtParCoupons if previous_mode else ql.IborCoupon.createIndexedCoupons)()
