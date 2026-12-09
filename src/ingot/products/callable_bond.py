"""Deterministic market-input callable fixed-rate bonds via QuantLib trees.

This is a separately identified model family, not the ORE LGM callable engine.
The ordinary bond, dated curve, settlement and schedule contracts are reused.
Only unconditional immediate full-redemption Bermudan call and put rights are
admitted; terms that the selected tree cannot represent are rejected explicitly.
"""
from __future__ import annotations

from dataclasses import replace
from math import fsum, isfinite

import QuantLib as ql

from ingot.cashflows.schedules import compile_schedule, _calendar, _convention, _ql_date, _pydate
from ingot.conventions.daycounts import day_counter
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import price_bond, _selected_curve, _discount_curve, _df
from ingot.products.callable_bond_terms import (
    BondExercise, CallableBondContract, CallableBondModel, G2CallableModel,
    HullWhiteCallableModel,
    ResolvedBondExercise, CallableBondPrice,
)


def _fixed_schedule(contract):
    terms = contract.coupon_terms
    schedule_calendar = _calendar(terms.calendar)
    # QuantLib's callable bond constructor has only one calendar and no
    # payment lag. Refuse a distinct calendar or lag rather than alter a leg.
    if (terms.payment_lag or schedule_calendar != _calendar(terms.payment_calendar)
            or schedule_calendar != _calendar(contract.settlement_calendar)):
        raise ValueError("callable tree requires one calendar and zero coupon payment lag")
    coupons = compile_schedule(terms)
    days = [_ql_date(coupons[0].accrual_start),
            *(_ql_date(coupon.accrual_end) for coupon in coupons)]
    schedule = ql.Schedule(days, schedule_calendar, _convention(terms.convention),
        _convention(terms.term_convention), ql.Period(terms.tenor),
        ql.DateGeneration.Forward if terms.rule == "Forward" else ql.DateGeneration.Backward,
        terms.end_of_month)
    return schedule, coupons


def _resolved_events(exercises, contract, underlying, coupons, curve):
    schedule = ql.CallabilitySchedule()
    resolved = []
    payment_dates = tuple(coupon.payment_date for coupon in coupons)
    reference = curve.referenceDate()
    dc = curve.dayCounter()
    for event in exercises:
        exercise_day = _ql_date(event.exercise_date)
        # QuantLib 1.44's DiscretizedCallableFixedRateBond snaps an exercise
        # in the next-week pre-coupon window to the coupon date. Refuse that
        # approximation: the exact contract event must remain on its own date.
        exercise_time = float(dc.yearFraction(reference, exercise_day))
        if any(event.exercise_date < payment and
               float(dc.yearFraction(reference, _ql_date(payment))) <= exercise_time + 1 / 52
               for payment in payment_dates):
            raise ValueError("exercise in QuantLib pre-coupon snapping window is unsupported")
        accrued = float(underlying.accruedAmount(exercise_day))
        # Native ORE's quote logic: Clean adds accrued; IncludeAccrual=false
        # subtracts it, even from a Dirty quote. QL accrued is used for its
        # own tree model. Adding any holder fee is an explicit contract term.
        dirty = (event.price_per100 + (accrued if event.price_type == "Clean" else 0.0)
                 - (0.0 if event.include_accrual else accrued) + event.fee_per100)
        if not isfinite(dirty) or dirty < 0:
            raise ValueError("effective dirty exercise redemption must be finite and nonnegative")
        redemption = contract.face_amount * dirty / 100.0
        if not isfinite(redemption):
            raise ValueError("exercise redemption amount must be finite")
        resolved.append(ResolvedBondExercise(event, accrued, dirty, redemption,
                                             event.exercise_date in payment_dates))
        schedule.append(ql.Callability(ql.BondPrice(dirty, ql.BondPrice.Dirty),
            ql.Callability.Call if event.exercise_type == "Call" else ql.Callability.Put,
            exercise_day))
    return schedule, tuple(resolved)


def _check_cashflows(instrument, stripped):
    """Reject any schedule construction discrepancy before option valuation."""
    flows = [(pd.date(), float(pd.amount())) for pd in instrument.cashflows()
             if _pydate(pd.date()) > stripped.asof]
    actual = [(_pydate(day), amount) for day, amount in flows]
    expected = [(row.payment_date, row.signed_amount) for row in stripped.cashflows]
    if len(actual) != len(expected) or any(
            day != day_ref or abs(amount - amount_ref) > max(1e-8, 1e-12 * abs(amount_ref))
            for (day, amount), (day_ref, amount_ref) in zip(actual, expected)):
        raise ValueError("QuantLib callable cashflows differ from the resolved ordinary bond")


def price_callable_bond(
    contract: CallableBondContract,
    market: MarketInputs,
    model: CallableBondModel,
    *,
    security_spread: float = 0.0,
    spread_on_income_curve: bool = True,
) -> CallableBondPrice:
    """Price using an identified QL Hull–White or G2 short-rate lattice.

    Curve and model parameters are supplied, not calibrated here. Settlement
    uses the same income-curve convention as ordinary cash bonds; monetary NPV
    includes the unaffected cashflows before settlement. Security spread is
    included in the model reference curve, not mapped to a hazard process.
    """
    if not isinstance(contract, CallableBondContract) or not isinstance(
            model, (HullWhiteCallableModel, G2CallableModel)):
        raise TypeError("resolved CallableBondContract and supported callable model required")
    if not isinstance(market, MarketInputs):
        raise TypeError("typed MarketInputs required")
    bond = contract.bond
    # Always value one instrument, so zero/negative holdings cannot change
    # the exercise decision or the per-100 quote.
    unit = replace(bond, holdings=1.0)
    stripped = price_bond(unit, market, security_spread=security_spread,
                          spread_on_income_curve=spread_on_income_curve)
    past = tuple(event for event in contract.exercises if event.exercise_date <= market.asof)
    if past and not contract.past_exercises_not_taken:
        raise ValueError("outstanding bond requires explicit confirmation past exercises were not taken")
    active = tuple(event for event in contract.exercises if event.exercise_date > market.asof)
    if any(event.exercise_date <= stripped.settlement_date for event in active):
        raise ValueError("live exercise on or before bond settlement is unsupported")
    if any(event.exercise_date >= stripped.maturity_date for event in active):
        raise ValueError("exercise must precede adjusted bond maturity")

    def result(npv, settlement_value, dirty, method, resolved=()):
        holding = bond.holdings
        signed_npv = holding * npv
        signed_option = holding * (npv - stripped.signed_npv)
        clean = dirty - stripped.accrued_per100
        values = (signed_npv, holding * settlement_value, holding * stripped.signed_accrued_amount,
                  clean, dirty, signed_option, holding * stripped.signed_npv)
        if not all(isfinite(value) for value in values):
            raise ValueError("callable valuation and holdings must yield finite monetary values")
        return CallableBondPrice(
            bond.trade_id, bond.security_id, bond.currency, market.asof,
            stripped.settlement_date, stripped.maturity_date,
            signed_npv, holding * settlement_value, holding * stripped.signed_accrued_amount,
            clean, dirty, stripped.accrued_per100, holding * stripped.signed_npv, signed_option,
            model, method, stripped.reference_curve_identity, stripped.income_curve_identity,
            security_spread, resolved, past)

    if not active:
        return result(stripped.signed_npv, stripped.signed_settlement_value,
                      stripped.dirty_price_per100, "ordinary_bond_no_live_exercise")

    schedule, coupons = _fixed_schedule(unit)
    reference = _selected_curve(market, bond.reference_curve_id, bond.currency)
    income = _selected_curve(market, bond.income_curve_id or bond.reference_curve_id, bond.currency)
    reference_curve = _discount_curve(reference, security_spread)
    income_curve = _discount_curve(income, security_spread if spread_on_income_curve else 0.0)
    handle = ql.YieldTermStructureHandle(reference_curve)
    terms = bond.coupon_terms
    counter = day_counter(terms.coupon_day_count)
    payment_convention = _convention(terms.payment_convention)
    settings = ql.Settings.instance()
    original_date = settings.evaluationDate
    original_ref_events = settings.includeReferenceDateEvents
    original_today = settings.includeTodaysCashFlows
    try:
        settings.evaluationDate = _ql_date(market.asof)
        settings.includeReferenceDateEvents = False
        settings.includeTodaysCashFlows = False
        underlying = ql.FixedRateBond(bond.settlement_days, bond.face_amount, schedule,
            [terms.fixed_rate], counter, payment_convention, bond.redemption_per100,
            _ql_date(bond.issue_date), schedule.calendar())
        _check_cashflows(underlying, stripped)
        rights, resolved = _resolved_events(active, unit, underlying, coupons, reference_curve)
        instrument = ql.CallableFixedRateBond(bond.settlement_days, bond.face_amount, schedule,
            [terms.fixed_rate], counter, payment_convention, bond.redemption_per100,
            _ql_date(bond.issue_date), rights)
        if (_pydate(instrument.settlementDate()) != stripped.settlement_date or
                _pydate(instrument.redemption().date()) != stripped.maturity_date):
            raise ValueError("QuantLib callable settlement/maturity differs from ordinary bond")
        _check_cashflows(instrument, stripped)
        if isinstance(model, HullWhiteCallableModel):
            short_rate_model = ql.HullWhite(handle, model.mean_reversion, model.volatility)
            valuation_method = "quantlib_hull_white_1f_tree"
        else:
            short_rate_model = ql.G2(
                handle, model.mean_reversion_a, model.volatility_a,
                model.mean_reversion_b, model.volatility_b, model.correlation)
            valuation_method = "quantlib_g2_2f_tree"
        instrument.setPricingEngine(ql.TreeCallableFixedRateBondEngine(short_rate_model, model.time_steps))
        ex_settlement_npv = float(instrument.NPV())
    finally:
        settings.evaluationDate = original_date
        settings.includeReferenceDateEvents = original_ref_events
        settings.includeTodaysCashFlows = original_today
    # QL excludes cashflows through settlement from the lattice. No exercise
    # is allowed there, so their source-bound ordinary NPV remains unaffected.
    before = fsum(row.signed_npv for row in stripped.cashflows if row.before_settlement)
    npv = ex_settlement_npv + before
    settlement_value = ex_settlement_npv / _df(income_curve, stripped.settlement_date)
    dirty = 100.0 * settlement_value / bond.face_amount
    return result(npv, settlement_value, dirty, valuation_method, resolved)


__all__ = ["BondExercise", "CallableBondContract", "HullWhiteCallableModel",
           "G2CallableModel", "CallableBondModel", "ResolvedBondExercise",
           "CallableBondPrice", "price_callable_bond"]
