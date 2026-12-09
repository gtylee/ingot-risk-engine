"""Native QuantLib instruments independently validate the common AAD kernels."""
from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest
import QuantLib as ql

from ingot.aad import (
    AdvanceFraContract, FxSpotQuote, NumericalBackend,
    differentiate_fra_npv, differentiate_fx_forward_npv,
    evaluate_fra_npv, evaluate_fx_forward_npv,
    prepare_fra_npv, prepare_fx_forward_npv,
)
from ingot.conventions.indices import make_index
from ingot.domain.context import ValuationContext
from ingot.domain.trades import FXForward
from ingot.errors import UnsupportedAnalyticsError
from ingot.market.native_inputs import DatedCurve, MarketConfiguration, MarketInputs
from ingot.products.fra import fra_settlement_amount


ASOF = date(2025, 1, 2)
START = date(2025, 4, 2)
END = date(2025, 10, 2)


def qdate(day):
    return ql.Date(day.day, day.month, day.year)


def pydate(day):
    return date(day.year(), day.month(), day.dayOfMonth())


def curve(curve_id, currency, dfs, day_count):
    return DatedCurve(curve_id, currency,
                      ((ASOF, 1.0), (date(2025, 7, 2), dfs[0]),
                       (date(2028, 1, 3), dfs[1])), day_count=day_count)


def fra_inputs(index_name, long, negative=False, alias=False):
    currency = index_name[:3]
    discount = curve("discount", currency, (1.002, 1.01) if negative else (.982, .91), "A365F")
    projection = curve("projection", currency, (1.012, 1.04) if negative else (.971, .87), "A360")
    index = make_index(index_name)
    c = AdvanceFraContract("FRA", currency, index_name, 2.1e6, -.002 if negative else .033,
                           long, START, pydate(index.maturityDate(qdate(START))))
    config = MarketConfiguration("m", {currency: discount.curve_id},
                                 {index_name: discount.curve_id if alias else projection.curve_id})
    market = MarketInputs(ASOF, (discount, projection), {}, "test-dated-inputs")
    return c, ValuationContext(ASOF, currency), market, config


def fx_inputs(report_currency, inverse, reverse=False):
    trade = FXForward("FX", "client", "net", END, "EUR", 1.2e6, "USD", 1.38e6)
    if reverse:
        trade = replace(trade, bought_currency="USD", bought_amount=1.38e6,
                        sold_currency="EUR", sold_amount=1.2e6)
    market = MarketInputs(ASOF, (curve("eur-d", "EUR", (1.001, .987), "A365F"),
                                 curve("usd-d", "USD", (.975, .86), "A360")), {}, "two-curves")
    config = MarketConfiguration("m", {"EUR": "eur-d", "USD": "usd-d"}, {})
    spot = FxSpotQuote("USD", "EUR", 1 / 1.125, "raw-inverse", ASOF) if inverse else FxSpotQuote("EUR", "USD", 1.125, "raw-direct", ASOF)
    return trade, ValuationContext(ASOF, report_currency), market, config, spot


def ql_curves(plan, values):
    handles = {}
    for physical in plan.physical_curves:
        # An unchanged source node uses the original raw DF; only bumped
        # physical zero nodes are reconstructed with the source clock.
        dfs = [1.0, *(df if values[pos - 1] == plan.factor_values[pos - 1]
                       else exp(-values[pos - 1] * t)
                       for (_, df), pos, t in zip(physical.knots[1:], physical.positions[1:],
                                                physical.times, strict=True))]
        clock = ql.Actual360() if physical.day_count == "A360" else ql.Actual365Fixed()
        qcurve = ql.DiscountCurve([qdate(d) for d, _ in physical.knots], dfs, clock)
        handles[physical.curve_id] = ql.YieldTermStructureHandle(qcurve)
    return {(b.currency, b.role, b.index): handles[b.curve_id] for b in plan.selection.curve_bindings}


def ql_fra(plan, values):
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = qdate(ASOF)
        roles = ql_curves(plan, values)
        c = plan.contract
        discount = roles[c.currency, "discount", None]
        index = make_index(c.index, forwarding_curve=roles[c.currency, "projection", c.index])
        value_date = qdate(c.start)
        maturity = index.fixingCalendar().adjust(qdate(c.end), index.businessDayConvention())
        fixing = index.fixingDate(value_date)
        accrual = index.dayCounter().yearFraction(value_date, maturity)
        assert (plan.adjusted_end, plan.fixing_date, plan.accrual) == (pydate(maturity), pydate(fixing), accrual)
        fra = ql.ForwardRateAgreement(index, value_date, maturity,
                                      ql.Position.Long if c.long else ql.Position.Short,
                                      c.strike, c.notional, discount)
        expected = fra_settlement_amount(c.notional, c.strike, index.fixing(fixing),
                                         accrual, long=c.long, settled_in_advance=True)
        assert fra.NPV() == pytest.approx(expected * discount.discount(qdate(c.start)), abs=1e-7)
        return fra.NPV()
    finally:
        ql.Settings.instance().evaluationDate = old


def ql_fx(plan, values):
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = qdate(ASOF)
        roles = ql_curves(plan, values)
        currencies = {"EUR": ql.EURCurrency(), "USD": ql.USDCurrency()}
        t = plan.trade
        traded_spot = values[-1] if plan.spot.base_currency == t.bought_currency else 1 / values[-1]
        fx = ql.FxForward(t.bought_amount, currencies[t.bought_currency],
                          t.sold_amount, currencies[t.sold_currency],
                          qdate(plan.settlement_date), False, 0, ql.NullCalendar())
        fx.setPricingEngine(ql.DiscountingFxForwardEngine(
            roles[t.bought_currency, "discount", None], roles[t.sold_currency, "discount", None],
            ql.QuoteHandle(ql.SimpleQuote(traded_spot))))
        return fx.NPV() if plan.selection.valuation_currency == t.bought_currency else fx.NPV() * traded_spot
    finally:
        ql.Settings.instance().evaluationDate = old


FRA_CASES = [("USD-LIBOR-3M", True, False, False),
             ("GBP-LIBOR-6M", False, False, False),
             ("EUR-EURIBOR-3M", True, True, False),
             ("USD-LIBOR-6M", False, False, True)]
FX_CASES = [(report, inverse, reverse) for report in ("EUR", "USD")
            for inverse in (False, True) for reverse in (False, True)]


@pytest.mark.parametrize("args", FRA_CASES)
def test_fra_numpy_native_value(args):
    plan = prepare_fra_npv(*fra_inputs(*args))
    assert len(plan.factor_values) == (2 if args[-1] else 4)
    actual = evaluate_fra_npv(plan, backend=NumericalBackend.numpy())
    assert float(actual) == pytest.approx(ql_fra(plan, plan.factor_values), abs=1e-7, rel=1e-12)


@pytest.mark.parametrize("args", FX_CASES)
def test_fx_numpy_native_value_and_orientation(args):
    t, c, m, cfg, spot = fx_inputs(*args)
    plan = prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=spot)
    assert plan.risk_axis.keys[-1] == spot.definition.key
    actual = evaluate_fx_forward_npv(plan, backend=NumericalBackend.numpy())
    assert float(actual) == pytest.approx(ql_fx(plan, plan.factor_values), abs=1e-7, rel=1e-12)
    other = replace(spot, base_currency=spot.quote_currency, quote_currency=spot.base_currency, rate=1/spot.rate)
    inverse = prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=other)
    assert inverse.identity != plan.identity
    assert float(evaluate_fx_forward_npv(inverse, backend=NumericalBackend.numpy())) == pytest.approx(float(actual), abs=1e-7)


def assert_gradient(plan, result, oracle, evaluate):
    assert result.npv == pytest.approx(oracle(plan, plan.factor_values), abs=1e-7, rel=1e-12)
    for i, (key, gradient) in enumerate(zip(result.gradient.factor_keys, result.gradient.values, strict=True)):
        for h in (1e-5, 1e-6, 1e-7):
            up, down = list(plan.factor_values), list(plan.factor_values)
            up[i] += h
            down[i] -= h
            fd = (oracle(plan, up) - oracle(plan, down)) / (2*h)
            scale = 1e-4 if key.kind == "ZERO_RATE" else 1.0
            tolerance = max(1e-5 if scale == 1e-4 else 1e-4, abs(fd*scale)*1e-6)
            assert abs((gradient - fd)*scale) <= tolerance
            numpy = NumericalBackend.numpy()
            graph_fd = (float(evaluate(plan, backend=numpy, factor_values=numpy.array(up)))
                        - float(evaluate(plan, backend=numpy, factor_values=numpy.array(down))))/(2*h)
            assert abs((gradient - graph_fd)*scale) <= tolerance


@pytest.mark.parametrize("args", FRA_CASES)
def test_fra_torch_native_gradient(args):
    pytest.importorskip("torch")
    plan = prepare_fra_npv(*fra_inputs(*args))
    result = differentiate_fra_npv(plan)
    assert len(result.rate_delta_per_bp) == len(plan.factor_values)
    assert not result.spot_delta_per_unit
    assert_gradient(plan, result, ql_fra, evaluate_fra_npv)


@pytest.mark.parametrize("args", FX_CASES)
def test_fx_torch_native_gradient(args):
    pytest.importorskip("torch")
    t, c, m, cfg, spot = fx_inputs(*args)
    plan = prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=spot)
    result = differentiate_fx_forward_npv(plan)
    assert len(result.rate_delta_per_bp) == 4
    assert result.spot_delta_per_unit == ((spot.definition.key, result.gradient.values[-1]),)
    assert result.gradient.units[-1] == f"currency_amount/{spot.quote_currency}_per_{spot.base_currency}"
    assert_gradient(plan, result, ql_fx, evaluate_fx_forward_npv)


def test_fra_rejects_wrong_period_fixing_currency_and_geometry():
    c, context, market, config = fra_inputs(*FRA_CASES[0])
    plan = prepare_fra_npv(c, context, market, config)
    with pytest.raises(UnsupportedAnalyticsError, match="named index"):
        prepare_fra_npv(replace(c, end=END), context, market, config)
    with pytest.raises(UnsupportedAnalyticsError, match="term IBOR"):
        prepare_fra_npv(replace(c, index="USD-SOFR"), context, market, config)
    with pytest.raises(UnsupportedAnalyticsError, match="trade-currency"):
        prepare_fra_npv(c, replace(context, base_currency="EUR"), market, config)
    with pytest.raises(UnsupportedAnalyticsError, match="future fixing"):
        prepare_fra_npv(c, replace(context, asof=plan.fixing_date), market, config)
    with pytest.raises(ValueError, match="geometry"):
        replace(plan, discount_point=plan.forward_start)


def test_fx_rejects_unbound_spot_dates_and_third_currency():
    t, c, m, cfg, spot = fx_inputs(*FX_CASES[0])
    plan = prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=spot)
    with pytest.raises(UnsupportedAnalyticsError, match="pair-local"):
        prepare_fx_forward_npv(t, replace(c, base_currency="GBP"), m, cfg, settlement_date=END, spot=spot)
    with pytest.raises(ValueError, match="precisely"):
        prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=replace(spot, base_currency="GBP"))
    with pytest.raises(ValueError, match="spot quote asof"):
        prepare_fx_forward_npv(t, c, m, cfg, settlement_date=END, spot=replace(spot, asof=date(2025, 1, 1)))
    with pytest.raises(UnsupportedAnalyticsError, match="future deliveries"):
        prepare_fx_forward_npv(t, c, m, cfg, settlement_date=ASOF, spot=spot)
    with pytest.raises(ValueError, match="orientation"):
        replace(plan, spot=FxSpotQuote(spot.quote_currency, spot.base_currency, 1/spot.rate, "inverse", ASOF))
    with pytest.raises(ValueError, match="geometry"):
        replace(plan, sold_discount=plan.bought_discount)
    values = np.array(plan.factor_values)
    values[-1] = 0.0
    with pytest.raises(ValueError, match="positive"):
        evaluate_fx_forward_npv(plan, backend=NumericalBackend.numpy(), factor_values=values)


def test_fx_settlement_date_is_explicit_and_curve_snapshot_remains_bound():
    t, c, m, cfg, spot = fx_inputs(*FX_CASES[0])
    settlement = date(2025, 10, 3)
    plan = prepare_fx_forward_npv(t, c, m, cfg, settlement_date=settlement, spot=spot)
    assert plan.settlement_date != t.maturity
    assert float(evaluate_fx_forward_npv(plan, backend=NumericalBackend.numpy())) == pytest.approx(
        ql_fx(plan, plan.factor_values), abs=1e-7)
    bound = plan.selection.curve_bindings
    same_curve = replace(bound[0], curve_id=bound[1].curve_id)
    bad_selection = replace(plan.selection, curve_bindings=(same_curve, bound[1]),
                            curve_sources=tuple(x for x in plan.selection.curve_sources if x[0] == bound[1].curve_id))
    with pytest.raises(ValueError, match="different currencies"):
        replace(plan, selection=bad_selection)
    # Same oriented axis and curve sources; a fresh quote is a different plan.
    changed = replace(plan, spot=replace(spot, rate=spot.rate + .01))
    assert changed.risk_axis.identity == plan.risk_axis.identity
    assert changed.identity != plan.identity
