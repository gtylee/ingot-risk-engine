"""Deterministic original Exposure FRA portfolio, with independent QL coupon check."""

from tests.fixtures.test_source_roots import NATIVE_ROOT
from collections import Counter
from datetime import date
from math import log
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_exposure_fra_overnight_portfolio


ORIGINAL = NATIVE_ROOT / 'Examples/Exposure/Input/ore_fra.xml'


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned ORE source unavailable")
def test_original_four_trade_dated_ledger_and_role_binding():
    result = price_exposure_fra_overnight_portfolio(ORIGINAL)
    assert Counter(row.trade_id for row in result.cashflows) == {
        "fra1": 1, "averageOIS": 30, "averageOIS1": 20, "averageOIS2": 10}
    assert result.scope.startswith("deterministic_pricing_only")
    assert set(result.npv_base) == {"fra1", "averageOIS", "averageOIS1", "averageOIS2"}
    assert all(row.payment_date >= result.market.asof for row in result.cashflows)
    assert all(row.discount_factor > 0 and row.fx_local_to_base > 0 for row in result.cashflows)
    assert result.max_independent_rate_residual < 1e-12
    assert result.npv_base["averageOIS"] == pytest.approx(
        result.npv_base["averageOIS1"] + result.npv_base["averageOIS2"], abs=1e-7)
    assert result.unfulfilled_analytics[0].startswith("curves:")
    assert "configured stochastic paths" in result.unfulfilled_analytics[1]
    assert "netting, credit and exposure aggregation" in result.unfulfilled_analytics[2]


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned ORE source unavailable")
def test_fra_payment_matches_quantlib_indexed_coupon_settlement():
    result = price_exposure_fra_overnight_portfolio(ORIGINAL)
    row = next(flow for flow in result.cashflows if flow.trade_id == "fra1")
    projection = result.market.roles["pricing"].index_curves["EUR-EURIBOR-6M"]
    index = ql.Euribor6M(ql.YieldTermStructureHandle(projection))
    old = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date.from_date(result.market.asof)
    try:
        start = ql.Date.from_date(row.accrual_start)
        end = ql.Date.from_date(row.accrual_end)
        coupon = ql.IborCoupon(start, 100_000_000.0, start, end,
                              index.fixingDays(), index, 1.0, -0.00001)
        coupon.setPricer(ql.BlackIborCouponPricer(
            ql.OptionletVolatilityStructureHandle(),
            ql.BlackIborCouponPricer.Black76,
            ql.QuoteHandle(ql.SimpleQuote(1.0)), True))
        independent_amount = coupon.amount() / (1.0 + coupon.accrualPeriod() * coupon.indexFixing())
        assert row.amount_local == pytest.approx(independent_amount, abs=1e-8)
        assert row.fixing_date == date(2016, 10, 26)
    finally:
        ql.Settings.instance().evaluationDate = old


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="pinned ORE source unavailable")
def test_usd_leg_local_to_base_and_signed_reconciliation():
    result = price_exposure_fra_overnight_portfolio(ORIGINAL)
    spot = result.market.roles["pricing"].fx_spots["EURUSD"]
    for row in result.cashflows:
        expected = row.amount_local * row.discount_factor / (spot if row.currency == "USD" else 1.0)
        assert row.present_value_base == pytest.approx(expected, abs=1e-8)
    first_fixed = next(row for row in result.cashflows if row.trade_id == "averageOIS2")
    first_float = next(row for row in result.cashflows if row.trade_id == "averageOIS1")
    assert first_fixed.amount_local < 0 < first_float.amount_local
    assert first_fixed.payment_date == date(2016, 8, 9)
    assert first_float.payment_date == date(2016, 5, 9)
    curve = result.market.roles["pricing"].index_curves["USD-FedFunds"]
    qstart, qend = ql.Date.from_date(first_float.accrual_start), ql.Date.from_date(first_float.accrual_end)
    tau = ql.Actual360().yearFraction(qstart, qend)
    takada_rate = log(curve.discount(qstart) / curve.discount(qend)) / tau + 0.000188
    assert first_float.projected_rate == pytest.approx(takada_rate, abs=1e-12)
