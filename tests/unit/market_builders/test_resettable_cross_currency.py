from datetime import date
from math import isfinite

import QuantLib as ql
import pytest

from ingot.market_builders import resettable_cross_currency as resettable_module
from ingot.market_builders.resettable_cross_currency import (
    ResettableBasisQuote,
    bootstrap_resettable_cross_currency_basis_curve,
    value_resettable_cross_currency_basis,
)
from ingot.market_builders.resettable_cross_currency_cashflows import resettable_cross_currency_basis_cashflows


@pytest.fixture(autouse=True)
def _restore_quantlib_settings():
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_mode = ql.IborCoupon.usingAtParCoupons()
    yield
    settings.evaluationDate = old_date
    if old_mode:
        ql.IborCoupon.createAtParCoupons()
    else:
        ql.IborCoupon.createIndexedCoupons()


def _curves():
    asof = ql.Date(5, ql.February, 2016)
    source = ql.FlatForward(asof, 0.02, ql.Actual365Fixed(), ql.Continuous)
    target = ql.FlatForward(asof, 0.01, ql.Actual365Fixed(), ql.Continuous)
    source.enableExtrapolation()
    target.enableExtrapolation()
    return asof, source, target


def test_reset_principal_ledger_uses_fx_fixing_value_dates_and_curve_forwards():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.JointCalendar(
        ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom(),
        ql.JoinHolidays,
    )
    start = calendar.advance(asof, 2, ql.Days)
    maturity = start + ql.Period(1, ql.Years)
    reference_index = ql.Euribor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(source)
    )
    reset_index = ql.USDLibor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(target)
    )

    result = value_resettable_cross_currency_basis(
        source_currency="EUR", target_currency="USD",
        fx_source_currency="EUR", fx_target_currency="USD",
        spot_conversion=1.2, reset_reference_date=start,
        start_date=start, maturity_date=maturity, settlement_days=2,
        calendar=calendar, fx_calendar=calendar,
        roll=ql.ModifiedFollowing, coupon_tenor=ql.Period(3, ql.Months),
        reference_index=reference_index, reset_index=reset_index,
        source_discount=source, target_discount=target,
    )

    assert len(result.principal_cashflows) == 8
    first_out, first_in = result.principal_cashflows[:2]
    assert first_out.fixing_date == date(2016, 2, 5)
    assert first_out.value_date == date(2016, 2, 9)
    assert first_out.event_date == date(2016, 2, 9)
    assert first_in.event_date == date(2016, 5, 9)
    assert first_out.amount_per_source_unit == pytest.approx(-1.2)
    assert first_in.amount_per_source_unit == pytest.approx(1.2)

    second_reset = result.principal_cashflows[2]
    second_start = ql.Date.from_date(second_reset.value_date)
    expected_notional = (
        1.2 * source.discount(second_start) / target.discount(second_start)
        * target.discount(start) / source.discount(start)
    )
    assert second_reset.fixing_date == date(2016, 5, 5)
    assert second_reset.amount_per_source_unit == pytest.approx(-expected_notional)


def test_resettable_fx_orientation_must_match_leg_currencies():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.TARGET()
    start = calendar.advance(asof, 2, ql.Days)
    reference_index = ql.Euribor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(source)
    )
    reset_index = ql.USDLibor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(target)
    )
    with pytest.raises(ValueError, match="FX orientation"):
        value_resettable_cross_currency_basis(
            source_currency="EUR", target_currency="USD",
            fx_source_currency="USD", fx_target_currency="EUR",
            spot_conversion=1.2, reset_reference_date=start,
            start_date=start, maturity_date=start + ql.Period(1, ql.Years),
            settlement_days=2, calendar=calendar, fx_calendar=calendar,
            roll=ql.ModifiedFollowing, coupon_tenor=ql.Period(3, ql.Months),
            reference_index=reference_index, reset_index=reset_index,
            source_discount=source, target_discount=target,
        )


def test_resettable_overnight_and_independent_coupon_tenors_resolve_fx_resets():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    fx_calendar = ql.JointCalendar(
        ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement), ql.JoinHolidays,
    )
    start = fx_calendar.advance(asof, 2, ql.Days)
    reference = ql.OvernightIndex(
        "EUR-ESTR-test", 0, ql.EURCurrency(), ql.TARGET(), ql.Actual360(),
        ql.YieldTermStructureHandle(source),
    )
    reset = ql.OvernightIndex(
        "USD-SOFR-test", 0, ql.USDCurrency(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.Actual360(),
        ql.YieldTermStructureHandle(target),
    )

    result = value_resettable_cross_currency_basis(
        source_currency="EUR", target_currency="USD",
        fx_source_currency="EUR", fx_target_currency="USD",
        spot_conversion=1.1, reset_reference_date=start,
        start_date=start, maturity_date=start + ql.Period(1, ql.Years),
        settlement_days=2, calendar=fx_calendar, fx_calendar=fx_calendar,
        roll=ql.ModifiedFollowing,
        reference_coupon_tenor=ql.Period(6, ql.Months),
        reset_coupon_tenor=ql.Period(3, ql.Months),
        reference_index=reference, reset_index=reset,
        source_discount=source, target_discount=target,
    )

    assert len(result.principal_cashflows) == 8
    assert result.principal_cashflows[0].amount_per_source_unit == pytest.approx(-1.1)
    assert result.principal_cashflows[1].amount_per_source_unit == pytest.approx(1.1)
    assert isfinite(result.fair_spread)


def test_resettable_overnight_default_coupon_tenor_is_three_months():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.TARGET()
    start = calendar.advance(asof, 2, ql.Days)
    reference = ql.OvernightIndex(
        "EUR-ESTR-default", 0, ql.EURCurrency(), calendar, ql.Actual360(),
        ql.YieldTermStructureHandle(source),
    )
    reset = ql.OvernightIndex(
        "USD-SOFR-default", 0, ql.USDCurrency(), calendar, ql.Actual360(),
        ql.YieldTermStructureHandle(target),
    )
    result = value_resettable_cross_currency_basis(
        source_currency="EUR", target_currency="USD",
        fx_source_currency="EUR", fx_target_currency="USD",
        spot_conversion=1.2, reset_reference_date=start,
        start_date=start, maturity_date=start + ql.Period(1, ql.Years),
        settlement_days=2, calendar=calendar, fx_calendar=calendar,
        roll=ql.ModifiedFollowing, reference_index=reference,
        reset_index=reset, source_discount=source, target_discount=target,
    )
    assert len(result.principal_cashflows) == 8


@pytest.mark.parametrize("side", ["EUR", "USD"])
def test_bootstrap_prepares_each_resettable_schedule_once_per_quote(monkeypatch, side):
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.JointCalendar(
        ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom(),
        ql.JoinHolidays,
    )
    start = calendar.advance(asof, 2, ql.Days)
    reference = ql.Euribor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(source))
    reset = ql.USDLibor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(target))
    quotes = []
    for years in (2, 3):
        maturity = start + ql.Period(years, ql.Years)
        valuation = value_resettable_cross_currency_basis(
            source_currency="EUR", target_currency="USD",
            fx_source_currency="EUR", fx_target_currency="USD",
            spot_conversion=1.2, reset_reference_date=start,
            start_date=start, maturity_date=maturity, settlement_days=2,
            calendar=calendar, fx_calendar=calendar,
            roll=ql.ModifiedFollowing, coupon_tenor=ql.Period(3, ql.Months),
            reference_index=reference, reset_index=reset,
            source_discount=source, target_discount=target,
        )
        quotes.append(ResettableBasisQuote(f"{years}Y", f"{years}Y", valuation.fair_spread))

    # Independently re-evaluate every interior trial with fresh discount
    # projections and the complete principal ledger, including both roles.
    solver = resettable_module.solve_bisection
    trials = []

    def audited(residual, *args, **kwargs):
        def compare(df):
            value = residual(df)
            assert value.hex() == residual(df, verify=True).hex()
            trials.append(value)
            return value
        return solver(compare, *args, **kwargs)

    monkeypatch.setattr(resettable_module, "solve_bisection", audited)
    prepared = []
    value_terms_prepared = []
    original = resettable_module.prepare_resettable_schedule
    original_value_terms = resettable_module._prepare_value_terms

    def count_preparation(*args, **kwargs):
        prepared.append((args[0], args[1]))
        return original(*args, **kwargs)

    def count_value_terms(*args, **kwargs):
        value_terms_prepared.append(len(args[0]))
        return original_value_terms(*args, **kwargs)

    monkeypatch.setattr(resettable_module, "prepare_resettable_schedule", count_preparation)
    monkeypatch.setattr(resettable_module, "_prepare_value_terms", count_value_terms)
    base_node = calendar.advance(asof, ql.Period(6, ql.Months), ql.ModifiedFollowing)
    curve, evidence = bootstrap_resettable_cross_currency_basis_curve(
        asof=asof, base_dates=(asof, base_node),
        base_discounts=(1.0, (source if side == "EUR" else target).discount(base_node)), quotes=tuple(quotes),
        source_currency="EUR", target_currency="USD",
        fx_source_currency="EUR", fx_target_currency="USD",
        spot_conversion=1.2, reset_reference_date=start, settlement_days=2,
        calendar=calendar, fx_calendar=calendar, roll=ql.ModifiedFollowing,
        coupon_tenor=ql.Period(3, ql.Months), reference_index=reference,
        reset_index=reset, fixed_source_discount=source, fixed_target_discount=target,
        calibrate_currency=side, day_counter=ql.Actual365Fixed(),
    )

    assert len(trials) > len(quotes)
    assert len(prepared) == len(quotes) == 2
    assert len(value_terms_prepared) == len(quotes)
    assert len(evidence) == 2
    assert max(abs(row.residual) for row in evidence) < 1e-10
    assert curve.referenceDate() == asof


def test_resettable_helper_cashflow_kernel_accepts_configured_gbp_usd_roles():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.JointCalendar(
        ql.UnitedKingdom(), ql.UnitedStates(ql.UnitedStates.Settlement),
        ql.JoinHolidays,
    )
    start = calendar.advance(asof, 2, ql.Days)
    reference = ql.GBPLibor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(source)
    )
    reset = ql.USDLibor(
        ql.Period(3, ql.Months), ql.YieldTermStructureHandle(target)
    )
    result = resettable_cross_currency_basis_cashflows(
        asof=asof,
        quote=ResettableBasisQuote("configured GBP/USD basis", "1Y", 0.001),
        source_currency="GBP", target_currency="USD", spot_conversion=1.3,
        reset_reference_date=start, settlement_days=2, calendar=calendar,
        fx_calendar=calendar, roll=ql.ModifiedFollowing,
        coupon_tenor=ql.Period(3, ql.Months), reference_index=reference,
        reset_index=reset, source_discount=source, target_discount=target,
    )

    assert [sum(flow.leg_no == leg for flow in result.cashflows)
            for leg in (0, 1, 2)] == [6, 4, 8]
    first_source = next(flow for flow in result.cashflows
                        if flow.leg_no == 0 and flow.cashflow_no == 1)
    first_reset = next(flow for flow in result.cashflows
                        if flow.leg_no == 2 and flow.cashflow_no == 1)
    first_target_coupon = next(flow for flow in result.cashflows
                               if flow.leg_no == 1 and flow.cashflow_no == 1)
    assert first_source.amount == -1_000_000.0
    assert first_reset.currency == "USD"
    assert first_reset.fixing_value == pytest.approx(1.3)
    assert first_target_coupon.notional == pytest.approx(1_300_000.0)

    bumped = resettable_cross_currency_basis_cashflows(
        asof=asof,
        quote=ResettableBasisQuote("configured GBP/USD basis", "1Y", 0.002),
        source_currency="GBP", target_currency="USD", spot_conversion=1.3,
        reset_reference_date=start, settlement_days=2, calendar=calendar,
        fx_calendar=calendar, roll=ql.ModifiedFollowing,
        coupon_tenor=ql.Period(3, ql.Months), reference_index=reference,
        reset_index=reset, source_discount=source, target_discount=target,
    )
    bumped_first_coupon = next(flow for flow in bumped.cashflows
                               if flow.leg_no == 0 and flow.cashflow_no == 2)
    assert bumped_first_coupon.amount - next(
        flow for flow in result.cashflows if flow.leg_no == 0 and flow.cashflow_no == 2
    ).amount == pytest.approx(0.001 * bumped_first_coupon.accrual * 1_000_000.0)


def test_resettable_cashflow_ledger_supports_six_month_reference_and_quarterly_fx_resets():
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.JointCalendar(
        ql.UnitedKingdom(), ql.UnitedStates(ql.UnitedStates.Settlement),
        ql.JoinHolidays,
    )
    start = calendar.advance(asof, 2, ql.Days)
    reference = ql.GBPLibor(ql.Period(6, ql.Months), ql.YieldTermStructureHandle(source))
    reset = ql.USDLibor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(target))
    args = dict(
        source_currency="GBP", target_currency="USD", fx_source_currency="GBP",
        fx_target_currency="USD", spot_conversion=1.3,
        reset_reference_date=start, start_date=start,
        maturity_date=start + ql.Period(1, ql.Years), settlement_days=2,
        calendar=calendar, fx_calendar=calendar, roll=ql.ModifiedFollowing,
        reference_coupon_tenor=ql.Period(6, ql.Months),
        reset_coupon_tenor=ql.Period(3, ql.Months),
        reference_index=reference, reset_index=reset,
        source_discount=source, target_discount=target,
    )
    quote = value_resettable_cross_currency_basis(**args)
    ledger = resettable_cross_currency_basis_cashflows(
        asof=asof,
        quote=ResettableBasisQuote("mixed tenor", "1Y", quote.fair_spread),
        source_currency="GBP", target_currency="USD", spot_conversion=1.3,
        reset_reference_date=start, settlement_days=2, calendar=calendar,
        fx_calendar=calendar, roll=ql.ModifiedFollowing,
        reference_coupon_tenor=ql.Period(6, ql.Months),
        reset_coupon_tenor=ql.Period(3, ql.Months),
        reference_index=reference, reset_index=reset,
        source_discount=source, target_discount=target,
    )
    assert [sum(flow.leg_no == leg for flow in ledger.cashflows)
            for leg in (0, 1, 2)] == [4, 4, 8]
    source_pv = sum(flow.amount * flow.discount_factor
                    for flow in ledger.cashflows if flow.leg_no == 0)
    target_pv = sum(flow.amount * flow.discount_factor
                    for flow in ledger.cashflows if flow.leg_no in (1, 2))
    assert source_pv + target_pv / 1.3 == pytest.approx(0.0, abs=1e-7)


def test_fair_spread_converts_leg_pv_at_market_spot_date_not_reset_anchor():
    """Native CrossCcySwapEngine rolls spot independently of the FX reset dates."""
    asof, source, target = _curves()
    ql.Settings.instance().evaluationDate = asof
    calendar = ql.JointCalendar(ql.TARGET(), ql.UnitedStates(ql.UnitedStates.Settlement))
    start = calendar.advance(asof, 2, ql.Days)
    market_spot_date = calendar.advance(asof, 1, ql.Days)
    # Separate discount and projection curves ensure a nonzero unspread PV.
    reference_projection = ql.FlatForward(asof, 0.03, ql.Actual365Fixed())
    reset_projection = ql.FlatForward(asof, 0.05, ql.Actual365Fixed())
    reference_index = ql.Eonia(ql.YieldTermStructureHandle(reference_projection))
    reset_index = ql.Sofr(ql.YieldTermStructureHandle(reset_projection))
    maturity = start + ql.Period("2Y")
    tenor = ql.Period("3M")
    schedule = ql.Schedule(start, maturity, tenor, calendar,
                           ql.ModifiedFollowing, ql.ModifiedFollowing,
                           ql.DateGeneration.Backward, False)
    reference_coupons = [ql.as_overnight_indexed_coupon(c) for c in
                         ql.OvernightLeg([1.0], schedule, reference_index)]
    reset_coupons = [ql.as_overnight_indexed_coupon(c) for c in
                     ql.OvernightLeg([1.0], schedule, reset_index)]
    spot = 1.2
    reference_pv = sum(c.amount() * source.discount(c.date()) for c in reference_coupons)
    reference_pv += source.discount(schedule[-1]) - source.discount(schedule[0])
    annuity = sum(c.accrualPeriod() * source.discount(c.date()) for c in reference_coupons)
    reset_pv = 0
    for c in reset_coupons:
        begin, end = c.accrualStartDate(), c.accrualEndDate()
        notional = (spot * source.discount(begin) / target.discount(begin)
                    * target.discount(start) / source.discount(start))
        reset_pv += notional * (c.amount() * target.discount(c.date())
                                - target.discount(begin) + target.discount(end))
    rolled_spot = spot * target.discount(market_spot_date) / source.discount(market_spot_date)
    expected = (reset_pv / rolled_spot - reference_pv) / annuity
    kwargs = dict(
        source_currency="EUR", target_currency="USD", fx_source_currency="EUR",
        fx_target_currency="USD", spot_conversion=spot, reset_reference_date=start,
        start_date=start, maturity_date=maturity, settlement_days=2, calendar=calendar,
        fx_calendar=calendar, roll=ql.ModifiedFollowing, coupon_tenor=tenor,
        reference_index=reference_index, reset_index=reset_index,
        source_discount=source, target_discount=target)
    actual = value_resettable_cross_currency_basis(
        **kwargs, fx_spot_settlement_date=market_spot_date)
    unrolled = value_resettable_cross_currency_basis(**kwargs)
    assert actual.fair_spread == pytest.approx(expected, abs=1e-13)
    assert actual.fair_spread != pytest.approx(unrolled.fair_spread, abs=1e-8)
    assert actual.principal_cashflows == unrolled.principal_cashflows
