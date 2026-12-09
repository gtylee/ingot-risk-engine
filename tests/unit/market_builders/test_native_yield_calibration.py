"""Native caller quotes compile to the same resolved helper economics, without XML."""
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from math import exp

import numpy as np
import pytest
import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.native_calibration_types import (
    AverageOisQuote, AverageOisSegment, DepositSegment, FraSegment,
    FuturePriceQuote, FuturesSegment, HelperPillarPolicy, IndexOverrideSpec, OisSegment,
    RateQuote, ResolvedAverageOisConventionSpec, ResolvedDepositConventionSpec,
    ResolvedFraConventionSpec, ResolvedFutureConventionSpec, ResolvedOisConventionSpec,
    ResolvedSwapConventionSpec, TermSwapSegment, YieldCurveRecipe,
)
from ingot.market.native_curve_calibration import build_yield_curve
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.helper_ql_state import source_curve_ql_state

ASOF = date(2024, 1, 2)
FUTURE_ASOF = date(2016, 2, 5)
QDATE = ql.Date.from_date


def flat(identifier, currency, asof, rate, *, clock="A365F"):
    denom = 360 if clock == "A360" else 365
    return DatedCurve(
        curve_id=identifier, currency=currency,
        knots=tuple((asof + timedelta(days=days), exp(-rate * days / denom))
                    for days in (0, 30, 365, 1825, 4380)),
        day_count=clock,
    )


def _flat_discount(asof, rate, clock=ql.Actual365Fixed()):
    return ql.FlatForward(QDATE(asof), rate, clock)


def _nodes(curve):
    curve.discount(curve.maxDate())
    return tuple((day.to_date(), float(curve.discount(day))) for day in curve.dates())


def _match(actual, expected):
    assert tuple(d for d, _ in actual.knots) == tuple(d for d, _ in expected)
    np.testing.assert_allclose([v for _, v in actual.knots], [v for _, v in expected],
                               atol=2e-12, rtol=0.)


def _pv(group):
    return sum(row.amount * row.discount_factor for row in group.cashflows)


def _rates():
    return tuple(RateQuote(quote_id=key, tenor=tenor, rate=value)
                 for key, tenor, value in (("short quote", "1Y", .03),
                                           ("unchanged middle", "5Y", .045),
                                           ("long/opaque/id", "10Y", .05)))


def _ois_terms(index="EUR-EONIA"):
    return ResolvedOisConventionSpec(
        identifier="my overnight rules", index_name=index, spot_lag=2,
        payment_lag=2, payment_frequency="Annual", payment_convention="Following",
        fixed_convention="ModifiedFollowing", fixed_day_counter="A360",
        fixed_calendar=None, payment_calendar=None, rule="Backward", end_of_month=False,
    )


def _swap_terms(**kwargs):
    return ResolvedSwapConventionSpec(
        identifier="my term rules", index_name="EUR-EURIBOR-6M", fixed_calendar=None,
        fixed_frequency="Annual", fixed_convention=None, fixed_day_counter="A360", **kwargs,
    )


@pytest.mark.parametrize("rate", [.005, .12])
def test_native_compounded_ois_distinct_discount_role_matches_independent_ql(rate):
    recipe = YieldCurveRecipe(
        curve_id="native projection", currency="EUR",
        segments=(OisSegment(convention=_ois_terms(), quotes=_rates()),),
        discount_curve_id="native collateral",
        extrapolate=True,
    )
    discount = flat("native collateral", "EUR", ASOF, rate)
    curve, receipt = build_yield_curve(ASOF, recipe, dependency_curves={discount.curve_id: discount})
    with source_curve_ql_state(ASOF, at_par_coupons=True):
        external = _flat_discount(ASOF, rate)
        index = ql.Eonia()
        helpers = [ql.OISRateHelper(
            2, ql.Period(row.tenor), row.rate, index, ql.YieldTermStructureHandle(external),
            telescopicValueDates=True, paymentLag=2,
            paymentConvention=ql.Following, paymentFrequency=ql.Annual,
            paymentCalendar=index.fixingCalendar(), averagingMethod=ql.RateAveraging.Compound,
            endOfMonth=False, fixedCalendar=index.fixingCalendar(), rule=ql.DateGeneration.Backward,
            convention=ql.ModifiedFollowing, fixedDayCount=ql.Actual360(),
        ) for row in _rates()]
        oracle = _nodes(ql.PiecewiseLogLinearDiscount(QDATE(ASOF), helpers, ql.Actual365Fixed()))
    _match(curve, oracle)
    assert curve.resolve(ASOF).source_identity == receipt.source_identity
    assert receipt.dependency_identities == ((discount.curve_id, discount.resolve(ASOF).source_identity),)
    assert receipt.quote_units == tuple((row.quote_id, "decimal_rate") for row in _rates())
    assert receipt.recipe is recipe and not receipt.unused_quote_ids
    assert len(receipt.pillars) == len(receipt.cashflows) == 3
    assert max(abs(row.residual) for row in receipt.pillars) < 1e-10
    for group in receipt.cashflows:
        assert abs(_pv(group)) < 2e-6
        assert all(flow.discount_factor == pytest.approx(external.discount(QDATE(flow.pay_date)), abs=1e-13)
                   for flow in group.cashflows)
    # Primal route transports identical economic nodes and receipt identity.
    without_rows, lean = build_yield_curve(ASOF, recipe, dependency_curves={discount.curve_id: discount},
                                          capture_cashflows=False)
    assert without_rows == curve
    assert lean.source_identity == receipt.source_identity and lean.pillars == receipt.pillars
    assert not lean.cashflows



@pytest.mark.parametrize(("currency", "index_name", "factory"), [
    ("GBP", "GBP-SONIA", ql.Sonia),
    ("JPY", "JPY-TONAR", ql.Tonar),
    ("USD", "USD-SOFR", ql.Sofr),
])
def test_native_index_deposit_and_overnight_swap_preserve_local_conventions(currency, index_name, factory):
    asof = date(2024, 1, 9)
    index = factory()
    terms = replace(_ois_terms(index_name), fixed_day_counter=index.dayCounter().name())
    deposit = DepositSegment(
        convention=ResolvedDepositConventionSpec("named overnight deposit", True, index_name),
        quotes=(RateQuote("deposit", "3M", .014, forward_start_days=2),),
    )
    recipe = YieldCurveRecipe(
        curve_id="local funding", currency=currency,
        segments=(deposit, OisSegment(terms, _rates())),
        day_count="ACT/360",
    )
    curve, receipt = build_yield_curve(asof, recipe)
    with source_curve_ql_state(asof, at_par_coupons=True):
        calendar = index.fixingCalendar()
        helpers = [ql.DepositRateHelper(.014, ql.Period("3M"), 2, calendar,
                       index.businessDayConvention(), index.endOfMonth(), index.dayCounter())]
        helpers.extend(ql.OISRateHelper(
            2, ql.Period(row.tenor), row.rate, index, telescopicValueDates=True,
            paymentLag=2, paymentConvention=ql.Following, paymentFrequency=ql.Annual,
            paymentCalendar=calendar, averagingMethod=ql.RateAveraging.Compound,
            endOfMonth=False, fixedCalendar=calendar, rule=ql.DateGeneration.Backward,
            convention=ql.ModifiedFollowing, fixedDayCount=index.dayCounter(),
        ) for row in _rates())
        oracle = _nodes(ql.PiecewiseLogLinearDiscount(QDATE(asof), helpers, ql.Actual360()))
    _match(curve, oracle)
    assert len(receipt.cashflows) == 4
    assert all(row.currency == currency for group in receipt.cashflows for row in group.cashflows)
    assert max(abs(row.residual) for row in receipt.pillars) < 1e-8


@pytest.mark.parametrize("at_par", [True, False])
def test_deposit_fra_term_swap_mixed_native_grid_matches_independent_quantlib(at_par):
    deposit = DepositSegment(
        convention=ResolvedDepositConventionSpec(identifier="non-index", index_based=False,
            calendar="TARGET", business_day_convention="MF", end_of_month=False,
            day_counter="A360", settlement_days=2),
        quotes=(RateQuote("deposit arbitrary ID", "6M", .022),),
    )
    fra = FraSegment(
        convention=ResolvedFraConventionSpec(identifier="forward rules", index_name="EUR-EURIBOR-6M"),
        quotes=(RateQuote("forward 6x12", "6M", .026, forward_start_tenor="6M"),),
    )
    swap = TermSwapSegment(convention=_swap_terms(),
        quotes=(RateQuote("two-year contract", "2Y", .028), RateQuote("five-year contract", "5Y", .034)))
    recipe = YieldCurveRecipe("term-proj", "EUR", (deposit, fra, swap), use_at_par_coupons=at_par)
    index = ql.Euribor6M()
    previous = index.timeSeries()
    original = tuple(zip(previous.dates(), previous.values()))
    settings = ql.Settings.instance()
    previous_today_policy = settings.enforcesTodaysHistoricFixings
    try:
        settings.enforcesTodaysHistoricFixings = True
        index.clearFixings(); index.addFixing(QDATE(ASOF), .45)
        with source_curve_ql_state(date(2025, 1, 2), at_par_coupons=not at_par):
            curve, receipt = build_yield_curve(ASOF, recipe, fixings={("EUR-EURIBOR-6M", ASOF): .30})
            # Today's selected and ambient fixing are both ignored for helper calibration.
            assert ql.Settings.instance().evaluationDate == QDATE(date(2025, 1, 2))
            assert ql.IborCoupon.usingAtParCoupons() == (not at_par)
            assert index.pastFixing(QDATE(ASOF)) == .45
            assert settings.enforcesTodaysHistoricFixings
        settings.enforcesTodaysHistoricFixings = False
        index.clearFixings()
        with source_curve_ql_state(ASOF, at_par_coupons=at_par):
            helpers = [ql.DepositRateHelper(.022, ql.Period("6M"), 2, ql.TARGET(),
                       ql.ModifiedFollowing, False, ql.Actual360()),
                       ql.FraRateHelper(.026, ql.Period("6M"), index,
                                        ql.Pillar.LastRelevantDate, ql.Date(), True)]
            helpers.extend(ql.SwapRateHelper(
                row.rate, ql.Period(row.tenor), index.fixingCalendar(), ql.Annual,
                index.businessDayConvention(), ql.Actual360(), index, ql.QuoteHandle(),
                ql.Period(0, ql.Days), ql.YieldTermStructureHandle(), index.fixingDays(),
                ql.Pillar.LastRelevantDate, ql.Date(), False, not at_par,
            ) for row in swap.quotes)
            oracle = _nodes(ql.PiecewiseLogLinearDiscount(QDATE(ASOF), helpers, ql.Actual365Fixed()))
        _match(curve, oracle)
    finally:
        settings.enforcesTodaysHistoricFixings = previous_today_policy
        index.clearFixings()
        if original:
            index.addFixings([d for d, _ in original], [v for _, v in original])
    assert len(receipt.pillars) == len(receipt.cashflows) == 4
    assert not receipt.calibration_fixings
    assert all(abs(p.residual) <= 1e-8 for p in receipt.pillars)
    deposit_group = next(g for g in receipt.cashflows if g.helper_type == "Deposit")
    interest, principal, initial = deposit_group.cashflows
    with source_curve_ql_state(ASOF, at_par_coupons=at_par):
        calendar = ql.TARGET()
        start = calendar.advance(QDATE(ASOF), 2, ql.Days)
        end = calendar.advance(start, ql.Period("6M"), ql.ModifiedFollowing, False)
        accrual = ql.Actual360().yearFraction(start, end)
    assert interest.accrual_start_date == start.to_date()
    assert interest.accrual_end_date == end.to_date()
    assert interest.accrual == accrual
    assert interest.amount == pytest.approx(.022 * accrual * 1e6, abs=1e-6)
    assert principal.amount == 1e6 and initial.amount == -1e6
    # ORE publishes the initial principal on as-of, rather than spot.
    assert initial.pay_date == ASOF
    assert _pv(deposit_group) == pytest.approx(
        (1. + .022 * accrual) * dict(oracle)[end.to_date()] * 1e6 - 1e6, abs=2e-6)
    assert all(abs(_pv(g)) < 2e-6 for g in receipt.cashflows if g.helper_type != "Deposit")


def test_term_subperiod_averaging_and_compounding_remain_distinct_without_source_file():
    outcomes = []
    for method in ("Averaging", "Compounding"):
        terms = _swap_terms(float_frequency="Annual", subperiod_coupon_type=method)
        recipe = YieldCurveRecipe("annual paid 6m reset", "EUR", (TermSwapSegment(terms, _rates()),),
                                  extrapolate=True)
        curve, receipt = build_yield_curve(ASOF, recipe)
        assert len(receipt.pillars) == len(receipt.cashflows) == 3
        assert max(abs(row.residual) for row in receipt.pillars) < 1e-10
        assert all(group.helper_type == "Subperiod Swap" and abs(_pv(group)) < 2e-6
                   for group in receipt.cashflows)
        outcomes.append(curve.knots[-1][1])
    assert abs(outcomes[0] - outcomes[1]) > 1e-5


def test_average_ois_composite_retains_both_inputs_cutoff_and_cashflow_repricing():
    terms = ResolvedAverageOisConventionSpec(
        identifier="averaged overnight", index_name="USD-FedFunds", spot_lag=2,
        fixed_tenor="6M", fixed_day_counter="30/360", fixed_calendar="US",
        fixed_convention="MF", fixed_payment_convention="MF", on_tenor="3M", rate_cutoff=2,
    )
    quotes = (AverageOisQuote("1Y", "rate-1", .035, "spread-1", .005),
              AverageOisQuote("3Y", "rate-3", .04, "spread-3", .009))
    recipe = YieldCurveRecipe("average projection", "USD", (AverageOisSegment(terms, quotes),),
                              discount_curve_id="disc", extrapolate=True)
    dependency = {"disc": flat("disc", "USD", ASOF, .12)}
    curve, receipt = build_yield_curve(ASOF, recipe, dependency_curves=dependency)
    assert len(receipt.quote_units) == 4 and not receipt.unused_quote_ids
    assert len(receipt.pillars) == len(receipt.cashflows) == 2
    for pillar, quote, group in zip(receipt.pillars, quotes, receipt.cashflows, strict=True):
        assert dict(pillar.source_quote_components) == {quote.rate_quote_id: quote.rate, quote.spread_quote_id: quote.spread}
        assert pillar.target_quote_id == quote.rate_quote_id
        assert pillar.target_implied_quote == pytest.approx(quote.rate, abs=1e-10)
        assert pillar.implied_quote == pytest.approx(quote.spread, abs=1e-10)
        assert group.helper_type == "Average OIS" and abs(_pv(group)) < 2e-6
        counts = [sum(row.leg_no == leg for row in group.cashflows) for leg in range(3)]
        assert counts[1] == counts[2] == 2 * counts[0]
    changed = []
    for field in ("rate", "spread"):
        bump = replace(quotes[-1], **{field: getattr(quotes[-1], field) + .0001})
        bumped = replace(recipe, segments=(AverageOisSegment(terms, (quotes[0], bump)),))
        trial, evidence = build_yield_curve(ASOF, bumped, dependency_curves=dependency)
        assert receipt.source_receipt != evidence.source_receipt
        changed.append(trial.knots[-1][1] - curve.knots[-1][1])
    assert changed[0] < -1e-5 and changed[1] > 1e-5


def _future_recipe(method="Averaging", overnight=True):
    months = ((1, 99.1), (2, 99.4), (3, 100.15), (4, 100.25)) if overnight else (
        (1, 99.1), (3, 100.15), (9, 100.25))
    terms = ResolvedFutureConventionSpec(
        identifier="exchange conventions", index_name="EUR-EONIA" if overnight else "EUR-EURIBOR-6M",
        netting_type=method, date_rule="FirstDayOfMonth" if overnight else "SecondThursday", calendar=None,
    )
    quotes = tuple(FuturePriceQuote(quote_id=f"caller-month-{month}", tenor="1M" if overnight else "6M",
                                  price=price, expiry_year=2016, expiry_month=month,
                                  exchange_code="CALLER EXCHANGE", overnight=overnight)
                   for month, price in months)
    return YieldCurveRecipe("futures", "EUR", (FuturesSegment(terms, quotes),), extrapolate=True)


@pytest.mark.parametrize("method", ["Averaging", "Compounding"])
def test_arrears_future_realised_rates_are_explicit_and_ambient_fixings_restored(method):
    recipe = _future_recipe(method)
    fixing = {("EUR-EONIA", date(2016, 2, d)): .01 + d*.001 for d in range(1, 5)}
    index = ql.Eonia(); original = tuple(zip(index.timeSeries().dates(), index.timeSeries().values()))
    try:
        index.clearFixings(); index.addFixing(ql.Date(1, 2, 2016), .5); index.addFixing(QDATE(FUTURE_ASOF), .6)
        ambient = tuple(zip(index.timeSeries().dates(), index.timeSeries().values()))
        curve, receipt = build_yield_curve(FUTURE_ASOF, recipe, fixings=fixing)
        assert tuple(zip(index.timeSeries().dates(), index.timeSeries().values())) == ambient
        with pytest.raises(UnsupportedInputError, match="missing source fixing"):
            build_yield_curve(FUTURE_ASOF, recipe)
        assert tuple(zip(index.timeSeries().dates(), index.timeSeries().values())) == ambient
        # Independent QL futures helper geometry, no INGOT source resolver.
        index.clearFixings(); index.addFixings([QDATE(d) for _, d in fixing], list(fixing.values()))
        with source_curve_ql_state(FUTURE_ASOF, at_par_coupons=True):
            calendar = index.fixingCalendar()
            helpers = []
            for quote in recipe.segments[0].quotes[1:]:
                ref = ql.Date(1, quote.expiry_month, quote.expiry_year)
                end = calendar.adjust(ref + ql.Period("1M"), ql.Following)
                start = calendar.adjust(end - ql.Period("1M"), ql.Following)
                helpers.append(ql.OvernightIndexFutureRateHelper(
                    ql.QuoteHandle(ql.SimpleQuote(quote.price)), start, end, index, ql.QuoteHandle(),
                    ql.RateAveraging.Simple if method == "Averaging" else ql.RateAveraging.Compound,
                    ql.Pillar.LastRelevantDate))
            oracle = _nodes(ql.PiecewiseLogLinearDiscount(QDATE(FUTURE_ASOF), helpers, ql.Actual365Fixed()))
        _match(curve, oracle)
    finally:
        index.clearFixings()
        if original:
            index.addFixings([d for d, _ in original], [v for _, v in original])
    assert receipt.unused_quote_ids == ("caller-month-1",)
    assert len(receipt.pillars) == len(receipt.cashflows) == 3
    assert receipt.quote_units == tuple((q.quote_id, "price_points") for q in recipe.segments[0].quotes)
    assert tuple(p.maturity for p in receipt.pillars) == (date(2016, 3, 1), date(2016, 4, 1), date(2016, 5, 2))
    assert max(abs(row.residual) for row in receipt.pillars) < 1e-8
    assert receipt.cashflows[0].cashflows[0].accrued_amount != 0.
    assert receipt.calibration_fixings == tuple((k[0], k[1], v) for k, v in sorted(fixing.items()))
    changed, after = build_yield_curve(FUTURE_ASOF, recipe, fixings={**fixing, ("EUR-EONIA", date(2016,2,1)): .05})
    assert abs(changed.knots[1][1] - curve.knots[1][1]) > 1e-5
    assert after.source_receipt != receipt.source_receipt


def test_term_futures_second_thursday_and_price_above_100():
    recipe = _future_recipe(overnight=False)
    curve, receipt = build_yield_curve(FUTURE_ASOF, recipe)
    assert receipt.unused_quote_ids == ("caller-month-1",)
    assert len(receipt.pillars) == len(receipt.cashflows) == 2
    assert receipt.pillars[0].quote == 100.15
    assert receipt.cashflows[0].cashflows[0].accrual_start_date == date(2016, 3, 10)
    assert max(abs(row.residual) for row in receipt.pillars) < 1e-8
    with source_curve_ql_state(FUTURE_ASOF, at_par_coupons=True):
        index = ql.Euribor6M()
        helpers = [ql.FuturesRateHelper(q.price, ql.Date.nthWeekday(2, ql.Thursday, q.expiry_month, q.expiry_year),
                                         index, 0., ql.Futures.Custom) for q in recipe.segments[0].quotes[1:]]
        _match(curve, _nodes(ql.PiecewiseLogLinearDiscount(QDATE(FUTURE_ASOF), helpers, ql.Actual365Fixed())))


def test_duplicate_policy_receipt_and_invalid_inputs_fail_closed():
    duplicate = (RateQuote("earlier quote", "1Y", .03), RateQuote("replacement quote", "1Y", .04), *_rates()[1:])
    recipe = YieldCurveRecipe("local", "EUR", (TermSwapSegment(_swap_terms(), duplicate),))
    _, receipt = build_yield_curve(ASOF, recipe)
    assert receipt.unused_quote_ids == ("earlier quote",)
    assert receipt.pillars[0].quote_key == "replacement quote"
    with pytest.raises(UnsupportedInputError, match="duplicate pillar"):
        build_yield_curve(ASOF, replace(recipe, segments=(TermSwapSegment(_swap_terms(), duplicate,
            HelperPillarPolicy(duplicate_pillar_policy="ThrowError")),)))
    for change in (
        {"segments": (OisSegment(replace(_ois_terms(), fixed_convention="Following"), _rates()),)},
        {"currency": "GBP"},
        {"segments": (FuturesSegment(ResolvedFutureConventionSpec("f","EUR-EURIBOR-6M","Compounding","IMM",None),
                                   _future_recipe(overnight=False).segments[0].quotes),)},
    ):
        with pytest.raises(ValueError):
            build_yield_curve(ASOF, replace(recipe, **change))
    with pytest.raises(ValueError, match="unique"):
        replace(recipe, segments=(*recipe.segments, *recipe.segments))
    with pytest.raises(ValueError, match="cutoff"):
        OisSegment(replace(_ois_terms(), rate_cutoff=1), _rates())
    external = replace(recipe, discount_curve_id="disc")
    for deps in ({}, {"disc":flat("disc", "USD", ASOF, .03)}, {"disc":flat("disc", "EUR", ASOF+timedelta(days=1), .03)}):
        with pytest.raises(ValueError):
            build_yield_curve(ASOF, external, dependency_curves=deps)
    with pytest.raises(ValueError, match="exactly"):
        build_yield_curve(ASOF, recipe, dependency_curves={"extra":flat("extra","EUR",ASOF,.03)})
    with pytest.raises(ValueError):
        RateQuote("bool", "1Y", True)
    with pytest.raises(ValueError):
        FuturePriceQuote("bad", "1M", -1., 2024, 2, "exchange", True)
    with pytest.raises(TypeError):
        FuturesSegment(_future_recipe().segments[0].convention, _rates())
    with pytest.raises(ValueError):
        AverageOisQuote("1Y", "same", .03, "same", .01)
    with pytest.raises(FrozenInstanceError):
        receipt.source_receipt = "changed"
