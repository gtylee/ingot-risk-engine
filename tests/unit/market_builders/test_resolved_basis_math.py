import pytest

from ingot.market_builders.basis_cashflows import (
    CompoundedBasisCoupon,
    DiscountedCashflow,
    ResettableBasisCoupon,
    fair_compounded_basis_spread,
    fair_resettable_basis_spread,
)
from ingot.market_builders.root_finding import solve_bisection


def test_compounded_basis_spread_uses_resolved_simple_observations():
    pay = (DiscountedCashflow(10.0, 0.9),)
    receive = (CompoundedBasisCoupon((0.10, 0.20), (0.5, 0.5), 0.8, 1.0),)
    expected = (9.0 - ((1.0 + 0.10 * 0.5) * (1.0 + 0.20 * 0.5) - 1.0) * 0.8) / 0.8
    assert fair_compounded_basis_spread(pay, receive) == pytest.approx(expected, abs=1e-15)


def test_resettable_basis_spread_includes_reset_principal_exchange():
    coupons = (
        ResettableBasisCoupon(
            0.01, 0.97, 0.25, 0.02, 0.96, 0.99, 0.98, 0.985, 0.995, 0.992),
        ResettableBasisCoupon(
            0.015, 0.93, 0.25, 0.025, 0.92, 0.98, 0.95, 0.975, 0.995, 0.985),
    )
    spot = 1.2
    ref_start, ref_end = 0.99, 0.90
    reference_pv = -ref_start + ref_end
    reset_pv = 0.0
    annuity = 0.0
    for row in coupons:
        notional = (spot * row.reference_start_discount / row.reset_start_discount
                    * row.reset_reset_discount / row.reference_reset_discount)
        reference_pv += row.reference_coupon_amount * row.reference_payment_discount
        reset_pv += notional * (
            row.reset_coupon_amount * row.reset_payment_discount
            - row.reset_start_discount + row.reset_end_discount)
        annuity += row.reference_accrual_fraction * row.reference_payment_discount
    expected = (reset_pv / spot - reference_pv) / annuity
    actual = fair_resettable_basis_spread(spot, ref_start, ref_end, coupons)
    assert actual == pytest.approx(expected, abs=1e-15)


def test_shared_bisection_returns_root_and_residual():
    root, residual = solve_bisection(lambda x: x * x - 2.0, 1.0, 2.0, iterations=64)
    assert root == pytest.approx(2.0**0.5, abs=2e-15)
    assert residual == pytest.approx(0.0, abs=2e-15)


def test_bisection_rejects_unbracketed_or_nonfinite_function():
    with pytest.raises(ValueError, match="not bracketed"):
        solve_bisection(lambda x: x * x + 1.0, -1.0, 1.0, iterations=8)
    with pytest.raises(ValueError, match="non-finite"):
        solve_bisection(lambda _: float("nan"), -1.0, 1.0, iterations=8)


def test_resolved_basis_cashflow_inputs_reject_invalid_discount_factors():
    with pytest.raises(ValueError, match="discount factor"):
        DiscountedCashflow(1.0, 0.0)
    with pytest.raises(ValueError, match="compounded coupon"):
        CompoundedBasisCoupon((0.01,), (), 0.99, 0.25)


def test_prepared_tenor_basis_relinks_trial_and_preserves_quote_order():
    import QuantLib as ql
    from ingot.market_builders.tenor_basis import (
        fair_tenor_basis_quote, prepare_tenor_basis_quote,
    )
    from ingot.market_types import ResolvedTenorBasisConventionSpec
    from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import source_curve_ql_state
    from datetime import date
    asof = ql.Date(5, 2, 2016)
    def curve(rate):
        return ql.FlatForward(asof, rate, ql.Actual365Fixed())
    terms = ResolvedTenorBasisConventionSpec('EUR-basis', 'EUR-EURIBOR-6M',
        'EUR-EURIBOR-3M', '6M', True, False, 'Compounding')
    receive, discount = curve(.015), curve(.009)
    trials = (curve(.012), curve(.03), curve(-.003))
    with source_curve_ql_state(date(2016,2,5)):
        args = (receive, discount, asof, terms, {})
        prepared = prepare_tenor_basis_quote(ql.Period('5Y'), trials[0], *args)
        results = []
        for trial in (*trials, trials[0]):
            expected_date, quote = fair_tenor_basis_quote(ql.Period('5Y'), trial, *args)
            assert prepared.maturity == expected_date
            result = prepared.implied_quote(trial)
            assert result == quote
            results.append(result)
        assert results[0] == results[-1] and len(set(results)) == 3
        ql.Settings.instance().evaluationDate = asof + 1
        with pytest.raises(ValueError, match="QuantLib valuation scope changed"):
            prepared.implied_quote(trials[0])
        ql.Settings.instance().evaluationDate = asof
        ql.IborCoupon.createIndexedCoupons()
        with pytest.raises(ValueError, match="QuantLib valuation scope changed"):
            prepared.implied_quote(trials[0])
        ql.IborCoupon.createAtParCoupons()
        assert prepared.implied_quote(trials[0]) == results[0]


def test_prepared_resettable_basis_matches_direct_resolved_kernel():
    import QuantLib as ql
    from datetime import date
    from ingot.market_builders.prepared_resettable_basis import prepare_resettable_basis_quote
    from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import source_curve_ql_state
    asof = ql.Date(5, 2, 2016)
    def curve(rate):
        return ql.FlatForward(asof, rate, ql.Actual365Fixed())
    cal = ql.JointCalendar(ql.UnitedKingdom(), ql.UnitedStates(ql.UnitedStates.Settlement))
    with source_curve_ql_state(date(2016,2,5)):
        reference = cal.advance(asof, 2, ql.Days)
        schedule = ql.Schedule(reference, reference + ql.Period('5Y'), ql.Period('3M'),
            cal, ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
        reference_curve, reset_curve = curve(.01), curve(.022)
        a = ql.GBPLibor(ql.Period('3M'), ql.YieldTermStructureHandle(reference_curve))
        b = ql.USDLibor(ql.Period('3M'), ql.YieldTermStructureHandle(reset_curve))
        left = tuple(ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg([1.], schedule, a))
        right = tuple(ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg([1.], schedule, b))
        prepared = prepare_resettable_basis_quote(reference_curve, left, right, reference, cal, 2)
        E = reference_curve.discount
        quotes = []
        for trial in (curve(.012), curve(.03), curve(-.002)):
            D = trial.discount
            direct = tuple(ResettableBasisCoupon(float(ec.amount()), float(E(ec.date())),
                float(ec.accrualPeriod()), float(uc.amount()), float(D(uc.date())),
                float(D(ec.accrualStartDate())), float(D(ec.accrualEndDate())),
                float(E(ec.accrualStartDate())), float(E(reference)), float(D(reference)))
                for ec, uc in zip(left, right))
            expected = fair_resettable_basis_spread(1.35, float(E(schedule[0])),
                float(E(schedule[-1])), direct)
            quote = prepared.implied_quote(trial, 1.35)
            assert quote == expected
            quotes.append(quote)
        assert len(set(quotes)) == 3
        ql.Settings.instance().evaluationDate = asof + 1
        with pytest.raises(ValueError, match="QuantLib valuation scope changed"):
            prepared.implied_quote(curve(.012), 1.35)
        ql.Settings.instance().evaluationDate = asof
        ql.IborCoupon.createIndexedCoupons()
        with pytest.raises(ValueError, match="QuantLib valuation scope changed"):
            prepared.implied_quote(curve(.012), 1.35)
        ql.IborCoupon.createAtParCoupons()
        assert prepared.implied_quote(curve(.012), 1.35) == quotes[0]
