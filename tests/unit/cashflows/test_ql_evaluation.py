from datetime import date
from math import exp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import QuantLib as ql

from ingot.cashflows.ql_evaluation import (
    DatedDiscountCurveInput, HistoricalIborCashflow,
    HistoricalIborEvaluationRequest, HistoricalOvernightCashflow,
    HistoricalOvernightEvaluationRequest, QuantLibCouponContext,
    evaluate_historical_overnight_batch, evaluate_historical_ibor,
    evaluate_historical_ibor_batch,
)


def _evaluate_historical_ibor(cashflow, **kwargs):
    kwargs.setdefault("use_at_par_coupons_curves", True)
    kwargs.setdefault("use_at_par_coupons_trades", True)
    kwargs.setdefault("calendar_identity", ("TARGET", "Following", "Following"))
    return evaluate_historical_ibor(cashflow, **kwargs)


@pytest.mark.parametrize("name,basis,fixing_date", [
    ("EUR-EURIBOR-3M", "Actual/360", date(2026, 3, 18)),
    ("GBP-LIBOR-3M", "Actual/365 (Fixed)", date(2026, 3, 20)),
    ("USD-LIBOR-3M", "Actual/360", date(2026, 3, 18)),
])
def test_named_index_historical_amount_and_independent_discount(name, basis, fixing_date):
    cashflow = HistoricalIborCashflow(name, date(2026, 3, 20), date(2026, 6, 22),
                                      date(2026, 6, 22), 1_000_000, basis, spread=.001)
    asof = date(2026, 4, 1)
    value = _evaluate_historical_ibor(cashflow, asof=asof,
                                     historical_fixings={fixing_date: .03},
                                     forward_flat_rate=.025, discount_flat_rate=.02,
                                     today_fixing="projected")
    days = (cashflow.accrual_end - cashflow.accrual_start).days
    fraction = days / (360 if basis == "Actual/360" else 365)
    independent = 1_000_000 * fraction * .031
    discount = exp(-.02 * (cashflow.payment_date - asof).days / 365)
    assert value.fixing_date == fixing_date
    assert value.fixing == .03
    assert value.accrual_fraction == pytest.approx(fraction, abs=1e-15)
    assert value.amount == pytest.approx(independent, abs=1e-10)
    assert value.npv == pytest.approx(independent * discount, abs=1e-10)
    assert value.swap_engine_npv == pytest.approx(value.npv, abs=1e-10)


@pytest.mark.parametrize("index_name,currency,calendar", [
    ("CHF-LIBOR-6M", "CHF", "London stock exchange"),
    ("JPY-LIBOR-6M", "JPY", "London stock exchange"),
    ("SEK-STIBOR-6M", "SEK", "Sweden"),
    ("RUB-MOSPRIME-3M", "RUB", "Russian settlement"),
])
def test_source_registered_non_eur_term_indices_and_fixing_override(
        index_name, currency, calendar):
    from ingot.conventions.indices import make_index, resolve_index

    convention = resolve_index(index_name)
    assert convention.currency == currency
    assert convention.fixing_calendar == calendar
    cashflow = HistoricalIborCashflow(
        index_name, date(2026, 3, 23), date(2026, 9, 23), date(2026, 9, 23),
        1_000_000, "Actual/Actual (ISDA)", fixing_days=0,
    )
    result = _evaluate_historical_ibor(
        cashflow, asof=date(2026, 3, 17), historical_fixings={},
        forward_flat_rate=.025, discount_flat_rate=.02, today_fixing="projected",
    )
    expected = make_index(index_name).fixingCalendar().advance(
        ql.Date(23, ql.March, 2026), 0, ql.Days,
    )
    assert result.fixing_date == date(expected.year(), expected.month(), expected.dayOfMonth())
    assert result.amount > 0


@pytest.mark.parametrize("index_name,fixing_days,day_count", [
    ("EUR-EONIA", 2, "Actual/360"),
    ("GBP-SONIA", 0, "Actual/365 (Fixed)"),
    ("CHF-TOIS", 1, "Actual/360"),
    ("JPY-TONAR", 2, "Actual/365 (Fixed)"),
    ("USD-FEDFUNDS", 2, "Actual/360"),
    ("EUR-EONIA", 1, "Actual/Actual (ISDA)"),
])
def test_source_registered_overnight_indices_apply_leg_fixing_days(
        index_name, fixing_days, day_count):
    from ingot.conventions.indices import make_overnight_index

    asof = date(2026, 3, 17)
    cashflow = HistoricalOvernightCashflow(
        date(2026, 3, 23), date(2026, 3, 27), date(2026, 3, 27),
        1_000_000, day_count=day_count, index_name=index_name,
        fixing_days=fixing_days,
    )
    context = QuantLibCouponContext(
        asof, {}, .025, .02, "projected", False, None, None,
        True, True, (index_name, str(fixing_days)),
    )
    value = evaluate_historical_overnight_batch((
        HistoricalOvernightEvaluationRequest(cashflow, context),
    ))[0]
    index = make_overnight_index(index_name)
    start = ql.Date(23, ql.March, 2026)
    expected = index.fixingCalendar().advance(start, -fixing_days, ql.Days)
    assert value.fixing_dates[0] == date(expected.year(), expected.month(), expected.dayOfMonth())
    assert value.amount > 0


def test_ore_act_act_token_is_actual_actual_isda():
    from ingot.conventions.daycounts import day_counter, year_fraction

    start, end = date(2024, 12, 31), date(2025, 1, 2)
    isda = ql.ActualActual(ql.ActualActual.ISDA)
    ql_fraction = isda.yearFraction(ql.Date(31, 12, 2024), ql.Date(2, 1, 2025))
    assert day_counter("ACT/ACT").name() == isda.name()
    assert year_fraction("ACT/ACT", start, end) == pytest.approx(ql_fraction, abs=1e-15)


def test_missing_required_history_and_today_policy():
    cashflow = HistoricalIborCashflow("GBP-LIBOR-3M", date(2026, 3, 20),
                                      date(2026, 6, 22), date(2026, 6, 22),
                                      100, "Actual/365 (Fixed)")
    args = dict(asof=date(2026, 3, 20), historical_fixings={},
                forward_flat_rate=.02, discount_flat_rate=.02)
    with pytest.raises(ValueError, match="missing required historical fixing"):
        _evaluate_historical_ibor(cashflow, **args, today_fixing="historical")
    projected = _evaluate_historical_ibor(cashflow, **args, today_fixing="projected")
    observed = _evaluate_historical_ibor(cashflow, **{**args, "historical_fixings":
                                                       {date(2026, 3, 20): .03}},
                                        today_fixing="historical")
    assert observed.fixing == .03
    assert projected.fixing != observed.fixing


def test_ibor_worker_skips_only_calendar_invalid_rows_and_keeps_required_fixing_gate(caplog):
    cashflow = HistoricalIborCashflow(
        "EUR-EURIBOR-3M", date(2026, 3, 20), date(2026, 6, 22),
        date(2026, 6, 22), 1_000_000, "Actual/360")
    args = dict(asof=date(2026, 4, 1), forward_flat_rate=.025,
                discount_flat_rate=.02, today_fixing="historical")
    required = {date(2026, 3, 18): .03}
    clean = _evaluate_historical_ibor(
        cashflow, historical_fixings=required, **args)
    with_invalid_calendar_row = _evaluate_historical_ibor(
        cashflow,
        historical_fixings={**required, date(2026, 3, 14): .099},
        **args)
    assert with_invalid_calendar_row == clean
    assert with_invalid_calendar_row.fixing == pytest.approx(.03)
    assert "calendar-invalid selected fixing" in caplog.text

    # The calendar-invalid row is not a substitute for a missing, valid
    # historical fixing required by the coupon.
    with pytest.raises(ValueError, match="missing required historical fixing"):
        _evaluate_historical_ibor(
            cashflow, historical_fixings={date(2026, 3, 14): .099}, **args)


def test_payment_date_boundary_is_explicit():
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                      date(2026, 6, 22), date(2026, 6, 22),
                                      100, "Actual/360")
    args = dict(asof=date(2026, 6, 22), historical_fixings={date(2026, 3, 18): .03},
                forward_flat_rate=.02, discount_flat_rate=.02,
                today_fixing="historical")
    excluded = _evaluate_historical_ibor(cashflow, **args)
    included = _evaluate_historical_ibor(cashflow, **args, include_settled_payment=True)
    assert excluded.npv == excluded.swap_engine_npv == 0
    assert included.npv == pytest.approx(included.amount, abs=1e-12)
    # QuantLib treats the one-leg Swap as expired on its payment date even
    # when CashFlows.npv explicitly includes that date's settlement flow.
    assert included.swap_engine_npv == 0


def test_parent_quantlib_settings_and_contaminated_history_survive_success_and_failure():
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    index = ql.Euribor3M()
    fixing = ql.Date(18, 3, 2026)
    index.addFixing(fixing, .09, True)
    try:
        settings.evaluationDate = ql.Date(1, 4, 2026)
        cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                          date(2026, 6, 22), date(2026, 6, 22),
                                          100, "Actual/360")
        args = dict(asof=date(2026, 4, 1), forward_flat_rate=.02,
                    discount_flat_rate=.02, today_fixing="historical")
        value = _evaluate_historical_ibor(cashflow, historical_fixings={date(2026, 3, 18): .03}, **args)
        assert value.fixing == .03
        with pytest.raises(ValueError, match="missing required historical fixing"):
            _evaluate_historical_ibor(cashflow, historical_fixings={}, **args)
        assert settings.evaluationDate == ql.Date(1, 4, 2026)
        assert index.fixing(fixing) == .09
    finally:
        index.clearFixings()
        settings.evaluationDate = previous


def test_reference_period_and_ex_coupon_are_explicit_inputs():
    with pytest.raises(ValueError, match="together"):
        HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                               date(2026, 6, 22), date(2026, 6, 22), 100,
                               "Actual/360", reference_period_start=date(2026, 3, 20))
    cashflow = HistoricalIborCashflow(
        "EUR-EURIBOR-3M", date(2026, 3, 20), date(2026, 6, 22),
        date(2026, 6, 22), 100, "Actual/360",
        reference_period_start=date(2026, 3, 20),
        reference_period_end=date(2026, 6, 22),
        ex_coupon_date=date(2026, 6, 19))
    result = _evaluate_historical_ibor(cashflow, asof=date(2026, 4, 1),
                                      historical_fixings={date(2026, 3, 18): .03},
                                      forward_flat_rate=.02, discount_flat_rate=.02,
                                      today_fixing="projected")
    assert result.amount > 0


@pytest.mark.parametrize("end", [date(2026, 4, 20), date(2026, 6, 22),
                                       date(2026, 9, 21)])
@pytest.mark.parametrize("gearing,spread", [(1.0, 0.0), (1.7, -.002)])
def test_projected_regular_short_long_coupon_uses_coupon_forecast(end, gearing, spread):
    start = date(2026, 3, 20)
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", start, end, end,
                                      1_000_000, "Actual/360",
                                      gearing=gearing, spread=spread)
    value = _evaluate_historical_ibor(cashflow, asof=date(2026, 3, 17),
                                     historical_fixings={}, forward_flat_rate=.025,
                                     discount_flat_rate=.02, today_fixing="projected")
    accrual = (end - start).days / 360
    expected_coupon_forecast = (exp(.025 * (end - start).days / 365) - 1) / accrual
    assert value.fixing == pytest.approx(expected_coupon_forecast, abs=1e-12)
    assert value.coupon_rate == pytest.approx(gearing * value.fixing + spread, abs=1e-12)
    assert value.amount == pytest.approx(1_000_000 * accrual * value.coupon_rate,
                                         abs=1e-10)
    assert value.npv == pytest.approx(value.amount * exp(-.02 * (end - date(2026, 3, 17)).days / 365),
                                      abs=1e-10)
    if end == date(2026, 4, 20):
        assert abs(value.index_fixing - value.fixing) > 5e-5


def test_today_published_fixing_is_coupon_applied_even_for_short_stub():
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 3, 20),
                                      date(2026, 4, 20), date(2026, 4, 20),
                                      1_000_000, "Actual/360", gearing=1.5, spread=.001)
    value = _evaluate_historical_ibor(cashflow, asof=date(2026, 3, 18),
                                     historical_fixings={date(2026, 3, 18): .03},
                                     forward_flat_rate=.025, discount_flat_rate=.02,
                                     today_fixing="historical")
    assert value.fixing == value.index_fixing == .03
    assert value.amount == pytest.approx(1_000_000 * 31 / 360 * (1.5 * .03 + .001), abs=1e-10)


def test_nonflat_dated_forward_knots_match_independent_ql_coupon():
    asof = date(2026, 3, 17)
    knots = ((asof, 1.0), (date(2026, 4, 17), .998),
             (date(2026, 10, 17), .984))
    forward = DatedDiscountCurveInput(asof, "EUR6M", "fixture:forward", "A365F", knots)
    discount = DatedDiscountCurveInput(asof, "EUR1D", "fixture:discount", "A365F",
                                       ((asof, 1.0), (date(2026, 10, 17), .99)))
    cashflow = HistoricalIborCashflow("EUR-EURIBOR-6M", date(2026, 3, 20),
                                      date(2026, 9, 21), date(2026, 9, 21),
                                      1_000_000, "Actual/360", gearing=1.2, spread=.001)
    value = _evaluate_historical_ibor(cashflow, asof=asof, historical_fixings={},
                                     forward_flat_rate=None, discount_flat_rate=None,
                                     forward_curve=forward, discount_curve=discount,
                                     today_fixing="projected")
    qd = lambda day: ql.Date(day.day, day.month, day.year)
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = qd(asof)
        direct_curve = ql.DiscountCurve([qd(day) for day, _ in knots],
                                        [df for _, df in knots], ql.Actual365Fixed(),
                                        ql.NullCalendar(), ql.LogLinear())
        index = ql.Euribor6M(ql.YieldTermStructureHandle(direct_curve))
        direct = ql.IborCoupon(qd(cashflow.payment_date), cashflow.nominal,
                               qd(cashflow.accrual_start), qd(cashflow.accrual_end),
                               index.fixingDays(), index, cashflow.gearing,
                               cashflow.spread, dayCounter=ql.Actual360())
        ql.setCouponPricer(ql.Leg([direct]), ql.BlackIborCouponPricer())
        assert value.fixing == pytest.approx(direct.indexFixing(), abs=1e-12)
        assert value.amount == pytest.approx(direct.amount(), abs=1e-10)
    finally:
        ql.Settings.instance().evaluationDate = old


def _coupon_context(**changes):
    values = dict(
        asof=date(2026, 3, 19),
        historical_fixings={date(2026, 3, 18): .03},
        forward_flat_rate=.025,
        discount_flat_rate=.02,
        today_fixing="historical",
        include_settled_payment=False,
        forward_curve=None,
        discount_curve=None,
        use_at_par_coupons_curves=True,
        use_at_par_coupons_trades=True,
        calendar_identity=("TARGET", "Following", "ModifiedFollowing",
                           "TARGET", "Following", "payment_lag=0"),
    )
    values.update(changes)
    return QuantLibCouponContext(**values)


def _ibor_request(context, *, end=date(2026, 4, 20), nominal=1_000_000):
    cashflow = HistoricalIborCashflow(
        "EUR-EURIBOR-3M", date(2026, 3, 20), end, end, nominal, "Actual/360")
    return HistoricalIborEvaluationRequest(cashflow, context)


def _assert_interleaved_context_batches(context_a, context_b, monkeypatch):
    requests = (_ibor_request(context_a, nominal=1_000_000),
                _ibor_request(context_b, end=date(2026, 6, 22), nominal=2_000_000),
                _ibor_request(context_a, end=date(2026, 9, 21), nominal=3_000_000))
    import ingot.cashflows.ql_evaluation as qle
    original = qle.subprocess.run
    launches = []

    def count_worker(args, *pargs, **kwargs):
        if (isinstance(args, (tuple, list)) and "-m" in args
                and args[args.index("-m") + 1] == "ingot.cashflows.ql_evaluation_worker"):
            launches.append(tuple(args))
        return original(args, *pargs, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(qle.subprocess, "run", count_worker)
        actual = evaluate_historical_ibor_batch(requests)
    assert len(launches) == 2
    isolated = tuple(evaluate_historical_ibor_batch((request,))[0]
                     for request in requests)
    assert actual == isolated


@pytest.mark.parametrize("change", [
    {"asof": date(2026, 3, 20)},
    {"historical_fixings": {date(2026, 3, 18): .031}},
    {"today_fixing": "projected"},
    {"include_settled_payment": True},
    {"forward_flat_rate": .026},
    {"discount_flat_rate": .021},
    {"use_at_par_coupons_curves": False},
    {"use_at_par_coupons_trades": False},
    {"calendar_identity": ("UK", "ModifiedFollowing", "Preceding",
                            "UK", "Following", "payment_lag=2")},
])
def test_interleaved_ibor_contexts_batch_only_when_full_context_matches(change, monkeypatch):
    base = _coupon_context()
    _assert_interleaved_context_batches(base, replace(base, **change), monkeypatch)


def test_dated_curve_identity_participates_in_interleaved_batch_context(monkeypatch):
    asof = date(2026, 3, 19)
    discount = DatedDiscountCurveInput(
        asof, "EUR1D", "fixture:discount", "A365F",
        ((asof, 1.0), (date(2026, 12, 19), .98)))
    forward_a = DatedDiscountCurveInput(
        asof, "EUR3M", "fixture:forward-a", "A365F",
        ((asof, 1.0), (date(2026, 12, 19), .975)))
    forward_b = replace(forward_a, source_id="EUR3M_ALT", source_identity="fixture:forward-b")
    base = _coupon_context(forward_flat_rate=None, discount_flat_rate=None,
                           forward_curve=forward_a, discount_curve=discount)
    other = replace(base, forward_curve=forward_b)
    _assert_interleaved_context_batches(base, other, monkeypatch)


def test_overnight_batch_preserves_each_coupon_value_and_fixing_sequence(monkeypatch):
    context = _coupon_context(asof=date(2026, 3, 17), historical_fixings={},
                              today_fixing="projected")
    requests = tuple(HistoricalOvernightEvaluationRequest(
        HistoricalOvernightCashflow(start, end, end, 1_000_000, .0005), context)
        for start, end in ((date(2026, 3, 20), date(2026, 4, 20)),
                           (date(2026, 4, 20), date(2026, 5, 20))))
    import ingot.cashflows.ql_evaluation as qle
    original = qle.subprocess.run
    launches = []

    def count_worker(args, *pargs, **kwargs):
        if (isinstance(args, (tuple, list)) and "-m" in args
                and args[args.index("-m") + 1] == "ingot.cashflows.ql_evaluation_worker"):
            launches.append(tuple(args))
        return original(args, *pargs, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(qle.subprocess, "run", count_worker)
        batched = evaluate_historical_overnight_batch(requests)
    isolated = tuple(evaluate_historical_overnight_batch((request,))[0]
                     for request in requests)
    assert len(launches) == 1
    assert batched == isolated


def test_parallel_conflicting_context_batches_keep_quantlib_state_isolated():
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    parent_index = ql.Euribor3M()
    parent_index.clearFixings()
    day = ql.Date(18, 3, 2026)
    parent_index.addFixing(day, .09, True)
    settings.evaluationDate = ql.Date(1, 4, 2026)
    left = _ibor_request(_coupon_context())
    right = _ibor_request(_coupon_context(
        asof=date(2026, 3, 20), historical_fixings={date(2026, 3, 18): .031},
        use_at_par_coupons_trades=False,
        calendar_identity=("UK", "ModifiedFollowing", "Preceding")))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            left_future = pool.submit(evaluate_historical_ibor_batch, (left,))
            right_future = pool.submit(evaluate_historical_ibor_batch, (right,))
            left_value = left_future.result()[0]
            right_value = right_future.result()[0]
        assert left_value == evaluate_historical_ibor_batch((left,))[0]
        assert right_value == evaluate_historical_ibor_batch((right,))[0]
        assert settings.evaluationDate == ql.Date(1, 4, 2026)
        assert parent_index.fixing(day) == .09
    finally:
        parent_index.clearFixings()
        settings.evaluationDate = previous


def test_batched_missing_fixing_fails_without_returning_partial_values():
    context = _coupon_context(asof=date(2026, 4, 1), historical_fixings={},
                              today_fixing="projected")
    valid = HistoricalIborEvaluationRequest(
        HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 4, 3),
                               date(2026, 6, 22), date(2026, 6, 22),
                               1_000_000, "Actual/360"), context)
    missing = HistoricalIborEvaluationRequest(
        HistoricalIborCashflow("EUR-EURIBOR-3M", date(2026, 1, 20),
                               date(2026, 4, 20), date(2026, 4, 20),
                               1_000_000, "Actual/360"), context)
    with pytest.raises(ValueError, match="missing required historical fixing"):
        evaluate_historical_ibor_batch((valid, missing))
