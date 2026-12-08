from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import QuantLib as ql

from ingot.adapters.product_inputs.ore_bermudan_swaption import resolve_ore_callable_swaption
from ingot.adapters.product_inputs.ore_exercise import resolve_ore_exercise_terms
from ingot.curve_views import curve_fingerprint
from ingot.lifecycle.exercise import (
    ExerciseSettlement, ExerciseStyle, FeeSettlementReference, SettlementMethod,
)
from ingot.products.bermudan_swaption import _schedules
from ingot.products.swap_leg_builder import (
    build_nonstandard_swap, coupon_legs, option_underlying_payer,
)
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_exercise_paths import (
    price_lgm_exercise_paths,
)
from ingot.scenario_pricing.lgm_exercise_policy import conditional_fit, exercise_decisions
from ingot.scenario_pricing.lgm_market import LgmCurveBinding, LgmScenarioMarket
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.grid import SimulationGrid
from ingot.simulation.lgm import LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.paths import ScenarioPaths, _grid_fingerprint


FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "ore_pinned_callable_swap_bermudan.xml"
CALENDARS = {"TARGET": ql.TARGET()}
DAY_COUNTERS = {"A360": ql.Actual360(), "ACT/ACT": ql.ActualActual(ql.ActualActual.ISDA)}
INDICES = {"EUR-EURIBOR-3M": ql.Euribor3M()}
ASOF = date(2030, 1, 2)
FEES = (-10_000.0, -9_000.0, -15_000.0, -15_000.0, -3_000.0, -2_500.0)


def test_negative_regression_continuation_never_exercises_zero_payoff():
    states = np.arange(-2.0, 3.0)
    future_values = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    continuation = conditional_fit(states, future_values, states)
    assert continuation[0] < 0.0
    decisions = exercise_decisions(np.zeros_like(states), continuation)
    assert not decisions.any()
    assert exercise_decisions(np.array([1.0]), np.array([0.5])).tolist() == [True]


class _Curve:
    def __init__(self, rate=0.025):
        self.reference_date = ASOF
        self.day_counter = "ACT/365F"
        self.interpolation = "flat-continuous"
        self.horizon = 40.0
        self.provenance = f"exercise-path-test:{rate}"
        self.extrapolation_policy = "flat-continuous"
        self.rate = rate

    def time_from_date(self, value):
        return (value - ASOF).days / 360.0

    def discount(self, time):
        return float(np.exp(-self.rate * time))

    def instantaneous_forward(self, _time):
        return self.rate


def _source(raw=None):
    raw = raw if raw is not None else FIXTURE.read_bytes()
    assert sha256(FIXTURE.read_bytes()).hexdigest() == "0950450fe0b6a14d5c8f8476d42c032ce9e35613f75e61c658543d72c97351d0"
    root = ET.fromstring(raw)
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    spec = resolve_ore_callable_swaption(
        trade, calendar_resolver=CALENDARS.__getitem__,
        day_counter_resolver=DAY_COUNTERS.__getitem__, index_resolver=INDICES.__getitem__,
    )
    terms = resolve_ore_exercise_terms(option, asof=ASOF,
                                       calendar_resolver=CALENDARS.__getitem__)
    return spec, terms, option


def _market(spec, terms, *, paths=4, rate_states=None, omit_fixing=None):
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    dates = {ASOF, *terms.exercise_dates, *terms.notice_dates, *terms.fee_payment_dates}
    for schedule in (fixed, floating):
        dates.update(date(schedule[i].year(), schedule[i].month(), schedule[i].dayOfMonth())
                     for i in range(len(schedule)))
        dates.update(date(schedule.calendar().adjust(schedule[i + 1], spec.underlying.payment_convention).year(),
                          schedule.calendar().adjust(schedule[i + 1], spec.underlying.payment_convention).month(),
                          schedule.calendar().adjust(schedule[i + 1], spec.underlying.payment_convention).dayOfMonth())
                     for i in range(len(schedule) - 1))
    dates.update(date(spec.underlying.index.fixingDate(floating[i]).year(),
                      spec.underlying.index.fixingDate(floating[i]).month(),
                      spec.underlying.index.fixingDate(floating[i]).dayOfMonth())
                 for i in range(len(spec.underlying.floating_notionals)))
    if omit_fixing is not None:
        dates.discard(omit_fixing)
    grid_dates = tuple(sorted(dates))
    times = tuple((day - ASOF).days / 360.0 for day in grid_dates)
    grid = SimulationGrid(grid_dates, times, "ACT/360")
    curve = _Curve()
    params = LGMParams.constant(0.0, 0.03, model_reference_date=ASOF,
                                model_day_counter="ACT/365F", provenance="manual-exercise-path")
    model = LGM1F(params)
    states = (np.zeros((len(grid_dates), paths)) if rate_states is None
              else np.asarray(rate_states, dtype=float))
    numeraires = np.vstack([model.numeraire(t, states[row], curve)
                            for row, t in enumerate(times)])
    identity = ScenarioIdentity("exercise-path-test", "EUR", "EUR", "LGM", ASOF,
                                "ACT/360", tuple(range(paths)))
    curve_hash = curve_fingerprint(curve, grid_dates, times)
    path_values = ScenarioPaths(
        {"EUR": states}, {}, {"EUR": numeraires}, grid, tuple(range(paths)),
        "EUR", "EUR", "LGM", identity, {"EUR": parameter_fingerprint(params)},
        "exercise-path-test-model", {"EUR": curve_hash, "Yield/EUR/EURIBOR3M": curve_hash},
        _grid_fingerprint(grid),
    )
    cross = CrossAssetLgmSpec("EUR", ("EUR",), (("EUR", params),), (("EUR", curve),),
                              (), ((1.0,),), "LGM", "ACT/360")
    return LgmScenarioMarket(
        path_values, cross, {"EUR": LgmCurveBinding("EUR", "EUR", curve)},
        {"EUR-EURIBOR-3M": LgmCurveBinding("EUR", "Yield/EUR/EURIBOR3M", curve)},
    )


def _trim_first_event(include_fee=True):
    raw = FIXTURE.read_bytes()
    root = ET.fromstring(raw)
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    for node in list(option.find("ExerciseDates"))[1:]:
        option.find("ExerciseDates").remove(node)
    if include_fee:
        fees = option.find("ExerciseFees")
        for node in list(fees)[1:]:
            fees.remove(node)
    else:
        option.remove(option.find("ExerciseFees"))
    return ET.tostring(root)


def _independent_event_value(spec, terms, curve, event=0):
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    u = spec.underlying
    notice = terms.notice_dates[event]
    notice_df = curve.discount(curve.time_from_date(notice))
    fixed_rates = u.fixed_rates
    gearings = u.floating_gearings
    spreads = u.floating_spreads
    payment_convention = u.payment_convention
    fixed_sign, float_sign = (-1.0, 1.0) if u.payer else (1.0, -1.0)
    value = 0.0
    for i, nominal in enumerate(u.fixed_notionals):
        if fixed[i] >= ql.Date(notice.day, notice.month, notice.year):
            payment = fixed.calendar().adjust(fixed[i + 1], payment_convention)
            amount = nominal * fixed_rates[i] * u.fixed_day_counter.yearFraction(fixed[i], fixed[i + 1])
            value += fixed_sign * amount * curve.discount(curve.time_from_date(
                date(payment.year(), payment.month(), payment.dayOfMonth()))) / notice_df
    for i, nominal in enumerate(u.floating_notionals):
        if floating[i] >= ql.Date(notice.day, notice.month, notice.year):
            payment = floating.calendar().adjust(floating[i + 1], payment_convention)
            fixing = u.index.fixingDate(floating[i])
            start = u.index.valueDate(fixing)
            end = u.index.maturityDate(start)
            accrual = u.index.dayCounter().yearFraction(start, end)
            forward = (curve.discount(curve.time_from_date(
                date(start.year(), start.month(), start.dayOfMonth()))) /
                curve.discount(curve.time_from_date(
                    date(end.year(), end.month(), end.dayOfMonth()))) - 1.0) / accrual
            amount = nominal * u.floating_day_counter.yearFraction(floating[i], floating[i + 1]) * (
                gearings[i] * forward + spreads[i])
            value += float_sign * amount * curve.discount(curve.time_from_date(
                date(payment.year(), payment.month(), payment.dayOfMonth()))) / notice_df
    if terms.exercise_fees:
        fee_date = terms.fee_payment_dates[event]
        value += FEES[event] * curve.discount(curve.time_from_date(fee_date)) / notice_df
    return value


def _independent_remaining_swap(spec, cutoff, valuation, curve):
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    u = spec.underlying
    discount_t = curve.discount(curve.time_from_date(valuation))
    fixed_sign, float_sign = (-1.0, 1.0) if u.payer else (1.0, -1.0)
    result = 0.0
    for i, nominal in enumerate(u.fixed_notionals):
        if fixed[i] >= ql.Date(cutoff.day, cutoff.month, cutoff.year):
            payment = fixed.calendar().adjust(fixed[i + 1], u.payment_convention)
            paydate = date(payment.year(), payment.month(), payment.dayOfMonth())
            if paydate > valuation:
                amount = nominal * u.fixed_rates[i] * u.fixed_day_counter.yearFraction(fixed[i], fixed[i + 1])
                result += fixed_sign * amount * curve.discount(curve.time_from_date(paydate)) / discount_t
    for i, nominal in enumerate(u.floating_notionals):
        if floating[i] >= ql.Date(cutoff.day, cutoff.month, cutoff.year):
            payment = floating.calendar().adjust(floating[i + 1], u.payment_convention)
            paydate = date(payment.year(), payment.month(), payment.dayOfMonth())
            if paydate > valuation:
                fixing = u.index.fixingDate(floating[i])
                start, end = u.index.valueDate(fixing), u.index.maturityDate(u.index.valueDate(fixing))
                accrual = u.index.dayCounter().yearFraction(start, end)
                forward = (curve.discount(curve.time_from_date(date(start.year(), start.month(), start.dayOfMonth()))) /
                           curve.discount(curve.time_from_date(date(end.year(), end.month(), end.dayOfMonth()))) - 1.0) / accrual
                amount = nominal * u.floating_day_counter.yearFraction(floating[i], floating[i + 1]) * (
                    u.floating_gearings[i] * forward + u.floating_spreads[i])
                result += float_sign * amount * curve.discount(curve.time_from_date(paydate)) / discount_t
    return result


def _deterministic_recursion(spec, terms, curve):
    event_values = [_independent_event_value(spec, terms, curve, i)
                    for i in range(len(terms.exercise_dates))]
    value = max(event_values[-1], 0.0)
    decisions = [-1] * len(event_values)
    if value > 0:
        decisions[-1] = len(event_values) - 1
    for event in range(len(event_values) - 2, -1, -1):
        next_date, date0 = terms.notice_dates[event + 1], terms.notice_dates[event]
        discount_ratio = curve.discount(curve.time_from_date(next_date)) / curve.discount(
            curve.time_from_date(date0))
        continuation = value * discount_ratio
        immediate = max(event_values[event], 0.0)
        if immediate > continuation:
            value, decisions[event] = immediate, event
        else:
            value = continuation
            if decisions[event + 1] >= 0:
                decisions[event] = decisions[event + 1]
    first_discount = curve.discount(curve.time_from_date(terms.notice_dates[0]))
    return value * first_discount, decisions[0]


def test_pinned_six_event_path_marks_match_independent_zero_vol_recursion():
    spec, terms, _ = _source()
    market = _market(spec, terms)
    curve = _Curve()

    result = price_lgm_exercise_paths(
        spec.underlying, terms, trade_id="PinnedCallable", long=spec.long,
        market=market, projection_index="EUR-EURIBOR-3M",
        calendar_resolver=CALENDARS.__getitem__,
    )
    expected, selected_event = _deterministic_recursion(spec, terms, curve)

    assert result.exercise_dates == terms.exercise_dates
    assert result.notice_dates == terms.notice_dates
    assert result.fee_payment_dates == terms.fee_payment_dates
    assert result.exercise_event_by_path == (selected_event,) * len(market.paths.path_ids)
    sign = 1.0 if spec.long else -1.0
    np.testing.assert_allclose(result.raw_marks[0], sign * expected, rtol=0, atol=2e-7)
    np.testing.assert_allclose(result.raw_marks / result.numeraire_values,
                               result.deflated_marks, rtol=1e-13, atol=1e-12)
    assert not result.raw_marks.flags.writeable
    assert not result.paid_fee_cashflows.flags.writeable
    assert not result.paid_coupon_cashflows.flags.writeable
    assert result.projection_index == spec.underlying.projection_index_id
    assert result.projection_curve_reference == "Yield/EUR/EURIBOR3M"
    assert result.projection_curve_reference != market.discount_curves["EUR"].reference
    # Exercise creates an actual signed payment ledger, not merely a fee
    # ledger. Rebuild expected coupon amounts from QuantLib's resolved legs so
    # stub reference periods, payment dates, gearing and option direction are
    # all represented in the independent check.
    option_payer = option_underlying_payer(
        spec.underlying.payer, long=spec.long,
        reverse_legs_for_long=spec.underlying.reverse_option_legs_for_long,
    )
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    ql_swap = build_nonstandard_swap(spec.underlying, fixed, floating, payer=option_payer)
    fixed_coupons, floating_coupons = coupon_legs(ql_swap)
    expected_coupon_flows = np.zeros_like(result.paid_coupon_cashflows)
    cutoff = terms.notice_dates[selected_event] if selected_event >= 0 else None
    if cutoff is not None:
        fixed_sign, float_sign = ((-1.0, 1.0) if option_payer else (1.0, -1.0))
        position = 1.0 if spec.long else -1.0
        for i, coupon in enumerate(fixed_coupons):
            if date(coupon.accrualStartDate().year(), coupon.accrualStartDate().month(),
                    coupon.accrualStartDate().dayOfMonth()) < cutoff:
                continue
            paydate = date(coupon.date().year(), coupon.date().month(), coupon.date().dayOfMonth())
            if paydate > ASOF:
                amount = (spec.underlying.fixed_notionals[i]
                          * (spec.underlying.fixed_rates or
                             (spec.underlying.fixed_rate,) * len(fixed_coupons))[i]
                          * coupon.accrualPeriod() * fixed_sign * position)
                expected_coupon_flows[result.dates.index(paydate), :] += amount
        for i, coupon in enumerate(floating_coupons):
            if date(coupon.accrualStartDate().year(), coupon.accrualStartDate().month(),
                    coupon.accrualStartDate().dayOfMonth()) < cutoff:
                continue
            paydate = date(coupon.date().year(), coupon.date().month(), coupon.date().dayOfMonth())
            if paydate <= ASOF:
                continue
            fixing = spec.underlying.index.fixingDate(floating[i])
            fixing_date = date(fixing.year(), fixing.month(), fixing.dayOfMonth())
            value_date = spec.underlying.index.valueDate(fixing)
            maturity = spec.underlying.index.maturityDate(value_date)
            value_day = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
            maturity_day = date(maturity.year(), maturity.month(), maturity.dayOfMonth())
            accrual = spec.underlying.index.dayCounter().yearFraction(value_date, maturity)
            forward = market.forward_rate(
                spec.underlying.projection_index_id, fixing_date,
                value_day, maturity_day, accrual,
            )
            gearings = spec.underlying.floating_gearings or (1.0,) * len(floating_coupons)
            spreads = spec.underlying.floating_spreads or (0.0,) * len(floating_coupons)
            amount = (spec.underlying.floating_notionals[i] * coupon.accrualPeriod()
                      * (gearings[i] * forward + spreads[i]) * float_sign * position)
            expected_coupon_flows[result.dates.index(paydate), :] += amount
    np.testing.assert_allclose(result.paid_coupon_cashflows, expected_coupon_flows,
                               rtol=0, atol=1e-9)
    if selected_event >= 0:
        row = result.dates.index(terms.fee_payment_dates[selected_event])
        np.testing.assert_allclose(result.paid_fee_cashflows[row],
                                   -FEES[selected_event], rtol=0, atol=1e-12)


def test_single_event_time_zero_price_and_unpaid_fee_payment_ledger():
    spec, terms, _ = _source(_trim_first_event())
    market = _market(spec, terms, paths=3)
    curve = _Curve()
    result = price_lgm_exercise_paths(
        spec.underlying, terms, trade_id="OneEvent", long=spec.long,
        market=market, projection_index="EUR-EURIBOR-3M",
        calendar_resolver=CALENDARS.__getitem__,
    )
    event = _independent_event_value(spec, terms, curve)
    expected = max(event, 0.0) * curve.discount(curve.time_from_date(terms.notice_dates[0]))
    sign = 1.0 if spec.long else -1.0

    np.testing.assert_allclose(result.raw_marks[0], sign * expected, rtol=0, atol=2e-7)
    if event > 0:
        assert result.exercise_event_by_path == (0, 0, 0)
        fee_row = result.dates.index(terms.fee_payment_dates[0])
        np.testing.assert_allclose(result.paid_fee_cashflows[fee_row],
                                   sign * FEES[0], rtol=0, atol=1e-12)
        assert np.count_nonzero(result.paid_fee_cashflows[:, 0]) == 1
        notice_row = result.dates.index(terms.notice_dates[0])
        fee_forward_value = FEES[0] * curve.discount(curve.time_from_date(
            terms.fee_payment_dates[0])) / curve.discount(curve.time_from_date(
                terms.notice_dates[0]))
        assert result.pending_fee_marks[notice_row, 0] == pytest.approx(
            sign * fee_forward_value, abs=1e-9)
        assert result.raw_marks[notice_row, 0] == pytest.approx(
            result.remaining_obligation_marks[notice_row, 0]
            + result.pending_fee_marks[notice_row, 0], abs=1e-9)
        expected_remaining = _independent_remaining_swap(
            spec, terms.notice_dates[0], terms.fee_payment_dates[0], curve)
        assert result.raw_marks[fee_row, 0] == pytest.approx(
            sign * expected_remaining, abs=2e-7)
        assert result.pending_fee_marks[fee_row, 0] == pytest.approx(0.0)
    else:
        assert result.exercise_event_by_path == (-1, -1, -1)


def test_one_event_controlled_states_choose_exercise_pathwise():
    spec, terms, _ = _source(_trim_first_event(include_fee=False))
    base = _market(spec, terms, paths=2)
    notice_row = base.paths.grid.calendar_dates.index(terms.notice_dates[0])
    states = np.zeros((len(base.paths.grid.calendar_dates), 2))
    states[notice_row:, 0] = 0.04
    states[notice_row:, 1] = -0.04
    market = _market(spec, terms, paths=2, rate_states=states)

    result = price_lgm_exercise_paths(
        spec.underlying, terms, trade_id="Controlled", long=True,
        market=market, projection_index="EUR-EURIBOR-3M",
        calendar_resolver=CALENDARS.__getitem__,
    )

    assert result.exercise_event_by_path[0] == 0
    assert result.exercise_event_by_path[1] == -1
    assert result.raw_marks[notice_row, 0] > 0
    assert result.raw_marks[notice_row, 1] == pytest.approx(0.0)


def test_missing_future_fixing_grid_date_fails_closed():
    spec, terms, _ = _source(_trim_first_event())
    fixing = date(spec.underlying.index.fixingDate(
        _schedules(spec.underlying, allow_resolved=True)[1][0]).year(),
        spec.underlying.index.fixingDate(
            _schedules(spec.underlying, allow_resolved=True)[1][0]).month(),
        spec.underlying.index.fixingDate(
            _schedules(spec.underlying, allow_resolved=True)[1][0]).dayOfMonth())
    market = _market(spec, terms, omit_fixing=fixing)

    with pytest.raises(ValueError, match="future floating fixing date"):
        price_lgm_exercise_paths(
            spec.underlying, terms, trade_id="MissingFixing", long=True,
            market=market, projection_index="EUR-EURIBOR-3M",
            calendar_resolver=CALENDARS.__getitem__,
        )
    with pytest.raises(ValueError, match="resolved source identity"):
        price_lgm_exercise_paths(
            spec.underlying, terms, trade_id="WrongIndex", long=True,
            market=_market(spec, terms), projection_index="EUR-EURIBOR-6M",
            calendar_resolver=CALENDARS.__getitem__,
        )


def test_same_currency_alias_cannot_bind_a_different_source_index():
    spec, terms, _ = _source(_trim_first_event())
    base = _market(spec, terms)
    projections = dict(base.projection_curves)
    projections["EUR-EURIBOR-6M"] = projections["EUR-EURIBOR-3M"]
    aliased = LgmScenarioMarket(
        base.paths, base.spec, base.discount_curves, projections,
        base.conditional_discount_curves, base.conditional_projection_curves,
        base.conditional_curve_grid,
    )
    with pytest.raises(ValueError, match="resolved source identity"):
        price_lgm_exercise_paths(
            spec.underlying, terms, trade_id="WrongIndex", long=True,
            market=aliased, projection_index="EUR-EURIBOR-6M",
            calendar_resolver=CALENDARS.__getitem__,
        )


def test_isma_stub_coupon_amount_is_preserved_in_exercise_path_ledger():
    spec, terms, _ = _source(_trim_first_event())
    fixed, floating = _schedules(spec.underlying, allow_resolved=True)
    fixed_stub = ql.Schedule(
        fixed[0], fixed[-1], ql.Period("1Y"), fixed.calendar(),
        fixed.businessDayConvention(), fixed.terminationDateBusinessDayConvention(),
        fixed.rule(), False, ql.Date(31, 1, 2036), ql.Date(),
    )
    fixed_day_counter = ql.ActualActual(ql.ActualActual.ISMA)
    underlying = replace(
        spec.underlying, fixed_schedule=fixed_stub,
        fixed_notionals=(10_000_000.0,) * (len(fixed_stub) - 1),
        fixed_rates=(0.01,) * (len(fixed_stub) - 1), fixed_rate=0.01,
        fixed_day_counter=fixed_day_counter,
    )
    market = _market(replace(spec, underlying=underlying), terms, paths=2)
    result = price_lgm_exercise_paths(
        underlying, terms, trade_id="IsmaStub", long=True, market=market,
        projection_index="EUR-EURIBOR-3M", calendar_resolver=CALENDARS.__getitem__,
    )

    ql_fixed_leg, _ = coupon_legs(build_nonstandard_swap(
        underlying, fixed_stub, floating, payer=True))
    first_coupon = ql_fixed_leg[0]
    naive_year_fraction = fixed_day_counter.yearFraction(
        first_coupon.accrualStartDate(), first_coupon.accrualEndDate())
    assert first_coupon.accrualPeriod() != pytest.approx(naive_year_fraction, abs=1e-12)
    assert result.exercise_event_by_path == (0, 0)
    paydate = date(first_coupon.date().year(), first_coupon.date().month(),
                   first_coupon.date().dayOfMonth())
    payment_row = result.dates.index(paydate)
    # The long CallableSwap option reverses the live receive-fixed direction:
    # this first post-notice fixed payment is therefore a signed outflow.
    np.testing.assert_allclose(
        result.paid_coupon_cashflows[payment_row],
        -10_000_000.0 * 0.01 * first_coupon.accrualPeriod(),
        rtol=0, atol=1e-9,
    )


def test_pathwise_route_rejects_unsupported_lifecycle_terms():
    spec, terms, _ = _source(_trim_first_event(include_fee=False))
    market = _market(spec, terms)
    arguments = dict(trade_id="Unsupported", long=True, market=market,
                     projection_index="EUR-EURIBOR-3M",
                     calendar_resolver=CALENDARS.__getitem__)

    with pytest.raises(ValueError, match="physical settlement only"):
        price_lgm_exercise_paths(spec.underlying, replace(
            terms, settlement=ExerciseSettlement.CASH,
            settlement_method=SettlementMethod.PAR_YIELD_CURVE), **arguments)
    with pytest.raises(ValueError, match="automatic-exercise terms"):
        price_lgm_exercise_paths(spec.underlying,
                                 replace(terms, automatic_exercise=True), **arguments)
    changed_notice = replace(terms, notice_dates=(terms.notice_dates[0] + timedelta(days=1),))
    with pytest.raises(ValueError, match="typed notice or fee dates"):
        price_lgm_exercise_paths(spec.underlying, changed_notice, **arguments)

    root = ET.fromstring(FIXTURE.read_bytes())
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    dates = option.find("ExerciseDates")
    for node in list(dates)[2:]:
        dates.remove(node)
    option.remove(option.find("ExerciseFees"))
    two_event = resolve_ore_exercise_terms(
        option, asof=ASOF, calendar_resolver=CALENDARS.__getitem__)
    american = replace(two_event, style=ExerciseStyle.AMERICAN,
                       fee_settlement_reference=FeeSettlementReference.NOTICE_DATE)
    with pytest.raises(ValueError, match="European or Bermudan"):
        price_lgm_exercise_paths(spec.underlying, american, **arguments)



def test_broken_coupon_exercise_preserves_original_fixing_payment_and_fee_ledger():
    # Move the first exercise from the swap start into both live coupon periods.
    root = ET.fromstring(_trim_first_event())
    trade = root.find("./Trade")
    option = trade.find("./CallableSwapData/OptionData")
    option.find("./ExerciseDates/ExerciseDate").text = "2035-11-15"
    ET.SubElement(option, "PayOffAtExpiry").text = "false"
    spec, whole_terms, _ = _source(ET.tostring(root))
    ET.SubElement(option, "MidCouponExercise").text = "true"
    from ingot.adapters.product_inputs.ore_physical_exercise import resolve_ore_physical_exercise_trade
    resolved = resolve_ore_physical_exercise_trade(trade, asof=ASOF,
        calendar_resolver=CALENDARS.__getitem__, day_counter_resolver=DAY_COUNTERS.__getitem__,
        index_resolver=INDICES.__getitem__)
    terms = resolved.terms
    assert terms.mid_coupon_exercise
    assert terms.notice_dates == whole_terms.notice_dates
    market = _market(spec, terms, paths=2)
    kwargs=dict(trade_id="broken-coupon",long=False,market=market,
        projection_index="EUR-EURIBOR-3M",calendar_resolver=CALENDARS.__getitem__)
    result=price_lgm_exercise_paths(spec.underlying,terms,**kwargs)
    whole=price_lgm_exercise_paths(spec.underlying,whole_terms,**kwargs)
    assert result.exercise_event_by_path == (0,0)
    assert whole.exercise_event_by_path == (0,0)
    fixed, floating = _schedules(spec.underlying,allow_resolved=True)
    legs=coupon_legs(build_nonstandard_swap(spec.underlying,fixed,floating))
    first=legs[1][0]
    py=lambda q: date(q.year(),q.month(),q.dayOfMonth())
    qfix=spec.underlying.index.fixingDate(floating[0])
    fixing=py(qfix)
    value=spec.underlying.index.valueDate(qfix)
    maturity=spec.underlying.index.maturityDate(value)
    rate=market.forward_rate("EUR-EURIBOR-3M",fixing,py(value),py(maturity),
        spec.underlying.index.dayCounter().yearFraction(value,maturity))
    start,end=py(first.accrualStartDate()),py(first.accrualEndDate())
    notice=terms.notice_dates[0]
    # Independent formula, model ACT/365F, and source approximate notice lag.
    fraction=((end-notice).days/365-2/365.25)/((end-start).days/365)
    assert 0 < fraction < 1
    payment=py(first.date())
    row=result.dates.index(payment)
    np.testing.assert_allclose(result.paid_coupon_cashflows[row],
        first.nominal()*first.accrualPeriod()*rate*fraction, rtol=0,atol=1e-8)
    np.testing.assert_array_equal(whole.paid_coupon_cashflows[row],0.)
    fee_row=result.dates.index(terms.fee_payment_dates[0])
    # Short option receives the holder's penalty.
    np.testing.assert_allclose(result.paid_fee_cashflows[fee_row],10_000.,atol=1e-10)
    assert np.count_nonzero(result.paid_fee_cashflows[:,0]) == 1
    assert np.all(result.pending_fee_marks[fee_row:]==0)



def test_two_broken_coupon_notices_high_first_penalty_selects_later_event():
    root=ET.fromstring(FIXTURE.read_bytes())
    trade=root.find("./Trade")
    option=trade.find("./CallableSwapData/OptionData")
    dates=option.find("ExerciseDates")
    for node in list(dates)[2:]: dates.remove(node)
    dates[0].text="2035-11-15"
    dates[1].text="2036-11-17"
    fees=option.find("ExerciseFees")
    for f in list(fees): fees.remove(f)
    ET.SubElement(fees,"ExerciseFee",{"type":"Absolute"}).text="100000000"
    ET.SubElement(fees,"ExerciseFee",{"type":"Absolute","startDate":"2036-01-01"}).text="10000"
    ET.SubElement(option,"PayOffAtExpiry").text="false"
    spec,_,_=_source(ET.tostring(root))
    ET.SubElement(option,"MidCouponExercise").text="true"
    terms=resolve_ore_exercise_terms(option,asof=ASOF,calendar_resolver=CALENDARS.__getitem__)
    market=_market(spec,terms,paths=4)
    marks=price_lgm_exercise_paths(spec.underlying,terms,trade_id="two-broken-coupons",long=False,
        market=market,projection_index="EUR-EURIBOR-3M",calendar_resolver=CALENDARS.__getitem__)
    assert marks.exercise_event_by_path == (1,1,1,1)
    assert "broken_coupon" in marks.scope
    first_notice_row=marks.dates.index(terms.notice_dates[0])
    second_notice_row=marks.dates.index(terms.notice_dates[1])
    second_fee_row=marks.dates.index(terms.fee_payment_dates[1])
    assert np.all(marks.paid_coupon_cashflows[:second_notice_row]==0)
    assert np.all(marks.paid_fee_cashflows[:second_fee_row]==0)
    np.testing.assert_array_equal(marks.paid_fee_cashflows[second_fee_row],10_000.)
    assert np.all(marks.remaining_obligation_marks[first_notice_row:second_notice_row]==0)
