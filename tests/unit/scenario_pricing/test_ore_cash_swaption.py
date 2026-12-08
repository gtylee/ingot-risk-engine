"""Cash swaption conditional annuity differs from physical delivery."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
import QuantLib as ql

from ingot.domain.cashflows import CashflowSpec
from ingot.scenario_pricing.ore_cash_swaption import (
    apply_cash_observation_exercise, cash_european_continuation, cash_par_yield_annuity_paths,
)
from ingot.scenario_pricing.ore_observation_exercise import fixed_annuity_paths, normal_option_continuation


class _ConditionalDiscountMarket:
    """Two distinct scenario discount curves; no exercise pricing dependence."""
    measure_currency = "GBP"
    dates = (date(2026, 1, 2), date(2026, 4, 2), date(2026, 7, 2), date(2027, 1, 4))
    paths = SimpleNamespace(grid=SimpleNamespace(calendar_dates=dates), path_ids=(0, 1))

    @staticmethod
    def cashflow_mark(currency, amount, valuation, payment):
        assert currency == "GBP"
        times = (payment - valuation).days / 365
        return amount * np.exp(-np.array([0.02, 0.04]) * times)


@pytest.mark.parametrize("payer", [False, True])
def test_cash_annuity_uses_conditional_forward_spread_corrected_and_actual_day_count(payer):
    market = _ConditionalDiscountMarket()
    start, mid, end = date(2026, 7, 2), date(2027, 1, 4), date(2027, 7, 2)
    days = ql.Thirty360(ql.Thirty360.BondBasis)
    flows = tuple(
        CashflowSpec("option", leg, i, payment, accrual_start, payment, accrual,
                     notional, payer if leg == 0 else not payer, "GBP",
                     **({"fixed_rate": fixed} if leg == 0 else
                        {"index": "GBP-LIBOR-6M", "spread": spread, "fixing_date": accrual_start}))
        for leg in (0, 1)
        for i, (accrual_start, payment, accrual, notional, fixed, spread) in enumerate(
            ((start, mid, .51, 15_000_000., .031, .002),
             (mid, end, .49, 9_000_000., .035, .004)))
    )
    forwards = np.array([.015, .065])
    annuity = fixed_annuity_paths(flows, market, until=start)
    marks = np.zeros_like(annuity)
    fixed_sign = -1 if payer else 1
    expected = np.zeros_like(annuity)
    expected_option = np.zeros_like(annuity)
    stddev = np.array([.02, .013, 0, 0])

    for row, day in enumerate(market.dates[:2]):
        fixed_npv = sum(market.cashflow_mark("GBP", f.fixed_rate*f.notional*f.accrual, day,f.pay_date)
                        for f in flows if f.leg_no == 0)
        spread_npv = sum(market.cashflow_mark("GBP",f.spread*f.notional*f.accrual,day,f.pay_date)
                         for f in flows if f.leg_no == 1)
        floating_npv = forwards*annuity[row]+spread_npv
        marks[row] = fixed_sign*(fixed_npv-floating_npv)
        spread_correction = spread_npv/annuity[row]
        strike = fixed_npv/annuity[row]-spread_correction
        for path in range(2):
            rate = ql.InterestRate(float(forwards[path]), days, ql.Compounded, ql.Annual)
            df = market.cashflow_mark("GBP", 1., day, start)[path]
            expected[row,path] = df*sum(f.notional*f.accrual*rate.discountFactor(
                ql.Date.from_date(start), ql.Date.from_date(f.pay_date)) for f in flows if f.leg_no == 0)
            expected_option[row,path] = ql.bachelierBlackFormula(
                ql.Option.Call if payer else ql.Option.Put, float(strike[path]),
                float(forwards[path]), float(stddev[row]), float(expected[row,path]))
    actual = cash_par_yield_annuity_paths(flows, market, fixed_day_counter=days,
        underlying_marks=marks, physical_annuity=annuity, until=start)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-8)
    option = cash_european_continuation(marks, annuity, actual, stddev)
    np.testing.assert_allclose(option, expected_option, rtol=2e-15, atol=1e-9)
    assert not np.allclose(annuity[:2], actual[:2])
    # CollateralizedCashPrice uses the physical discount annuity, but still
    # extinguishes the option after payment rather than delivering a swap.
    np.testing.assert_equal(cash_european_continuation(marks, annuity, annuity, stddev),
                            normal_option_continuation(marks, annuity, stddev))
    invalid = marks.copy()
    invalid[0] = fixed_sign * (fixed_npv + 2.0 * annuity[0])
    with pytest.raises(ValueError, match="annual-compounding domain"):
        cash_par_yield_annuity_paths(flows, market, fixed_day_counter=days,
            underlying_marks=invalid, physical_annuity=annuity, until=start)


@pytest.mark.parametrize("long", [True, False])
def test_cash_exercise_at_first_observation_is_not_physical_residual(long):
    dates = _ConditionalDiscountMarket.dates
    notice = date(2026, 5, 2)
    continuation = np.array([[30, 20], [25, 18], [0, 0], [0, 0]])
    residual = np.array([[10, -20], [15, -10], [100, -200], [55, -50]])
    result = apply_cash_observation_exercise(dates=dates, notices=(notice,), payment_dates=(notice,),
        continuation=continuation, residual_marks=(residual,), long=long)
    assert result.effective_dates == (dates[2],)
    assert result.exercise_event_by_path == (0, -1)
    np.testing.assert_equal(result.marks[:2], continuation[:2] * (1 if long else -1))
    np.testing.assert_equal(result.marks[2:], 0)
    assert not result.marks.flags.writeable
    invalid = continuation.copy()
    invalid[-1] = 1.
    with pytest.raises(ValueError, match="zero after its last notice"):
        apply_cash_observation_exercise(dates=dates, notices=(notice,), payment_dates=(notice,),
            continuation=invalid, residual_marks=(residual,), long=long)
    with pytest.raises(ValueError, match="immediate settlement"):
        apply_cash_observation_exercise(dates=dates, notices=(notice,), payment_dates=(dates[-1],),
            continuation=continuation, residual_marks=(residual,), long=long)

def test_bermudan_cash_stops_only_exercised_paths_at_first_successful_notice():
    dates = _ConditionalDiscountMarket.dates
    notices = (date(2026, 3, 2), date(2026, 5, 2))
    continuation = np.array([[30, 20, 25], [25, 18, 15], [0, 0, 0], [0, 0, 0]])
    residual = np.array([[10, -20, 0], [30, 10, -12], [100, 30, -5], [55, 50, 50]])
    result = apply_cash_observation_exercise(
        dates=dates, notices=notices, payment_dates=notices,
        continuation=continuation, residual_marks=(residual, residual), long=True)
    assert result.effective_dates == (dates[1], dates[2])
    assert result.exercise_event_by_path == (0, 1, -1)
    np.testing.assert_equal(result.marks, [[30,20,25],[0,18,15],[0,0,0],[0,0,0]])
