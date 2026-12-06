import math
from dataclasses import replace

import pytest
import QuantLib as ql

from ingot.products.multileg_swaption import (
    MultiLegSwaptionSpec,
    OptionLeg,
    price_multileg_swaption,
)


def _spec(*, cash: bool = False, position: float = 1.0, premium: bool = False,
          lognormal: bool = False):
    asof = ql.Date(2, ql.January, 2024)
    calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    discount_curve = ql.YieldTermStructureHandle(
        ql.FlatForward(asof, 0.04, ql.Actual365Fixed()))
    index = ql.USDLibor(ql.Period("3M"), discount_curve)
    start = calendar.advance(asof, ql.Period("1Y"), ql.Following)
    end = calendar.advance(start, ql.Period("5Y"), ql.Following)
    fixed_schedule = ql.Schedule(
        start, end, ql.Period("1Y"), calendar, ql.ModifiedFollowing,
        ql.ModifiedFollowing, ql.DateGeneration.Forward, False,
    )
    float_schedule = ql.Schedule(
        start, end, ql.Period("3M"), calendar, ql.ModifiedFollowing,
        ql.ModifiedFollowing, ql.DateGeneration.Forward, False,
    )
    swap = ql.VanillaSwap(
        ql.VanillaSwap.Payer, 25_000_000.0, fixed_schedule, 0.045,
        ql.Actual360(), float_schedule, index, 0.0, ql.Actual360(),
        ql.ModifiedFollowing,
    )
    exercise = calendar.advance(asof, ql.Period("6M"), ql.Following)
    vols = ql.Matrix(2, 2)
    for i in range(2):
        for j in range(2):
            vols[i][j] = 0.20 if lognormal else 0.01
    vol_type = ql.ShiftedLognormal if lognormal else ql.Normal
    shifts = ql.Matrix(2, 2)
    for i in range(2):
        for j in range(2):
            shifts[i][j] = 0.02
    volatility = ql.SwaptionVolatilityMatrix(
        calendar, ql.ModifiedFollowing,
        [ql.Period("6M"), ql.Period("1Y")],
        [ql.Period("5Y"), ql.Period("7Y")],
        vols, ql.Actual365Fixed(), True, vol_type,
        shifts if lognormal else ql.Matrix(),
    )
    settlement_type = ql.Settlement.Cash if cash else ql.Settlement.Physical
    settlement_method = ql.Settlement.ParYieldCurve if cash else ql.Settlement.PhysicalOTC
    return MultiLegSwaptionSpec(
        asof, exercise,
        (OptionLeg(tuple(swap.fixedLeg()), True), OptionLeg(tuple(swap.floatingLeg()), False)),
        discount_curve, volatility, settlement_type, settlement_method,
        position=position,
        premium_amount=250_000.0 if premium else 0.0,
        premium_pay_date=exercise if premium else None,
    )


def test_usd_multileg_bachelier_price_uses_resolved_legs_and_settlement_annuity():
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = ql.Date(2, ql.January, 2024)
        physical = price_multileg_swaption(_spec())
        cash = price_multileg_swaption(_spec(cash=True))
    assert physical.additional_results["fixedBps"] < 0
    assert physical.annuity != cash.annuity
    option_type = ql.Option.Call
    expected = ql.bachelierBlackFormula(
        option_type, physical.strike, physical.forward,
        physical.std_dev, physical.annuity,
    )
    assert physical.option_pv == pytest.approx(expected, abs=1e-8)
    assert physical.total_pv == physical.option_pv
    assert math.isfinite(physical.additional_results["delta"])
    assert math.isfinite(physical.additional_results["vega"])


def test_short_position_and_cash_premium_are_signed_in_underlying_currency():
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = ql.Date(2, ql.January, 2024)
        long = price_multileg_swaption(_spec(premium=True))
        short = price_multileg_swaption(_spec(position=-1.0, premium=True))
    assert short.option_pv == -long.option_pv
    assert short.premium_pv == -long.premium_pv
    assert short.total_pv == -long.total_pv


def test_usd_shifted_lognormal_multileg_matches_quantlib_black_formula():
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = ql.Date(2, ql.January, 2024)
        spec = _spec(lognormal=True)
        result = price_multileg_swaption(spec)
        shift = spec.volatility.shift(spec.exercise_date, ql.Period("5Y"))
        expected = ql.blackFormula(
            ql.Option.Call, result.strike, result.forward, result.std_dev,
            result.annuity, shift,
        )
    assert result.option_pv == pytest.approx(expected, abs=1e-8)


def test_multileg_swaption_rejects_discount_curve_with_wrong_reference_date():
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = ql.Date(2, ql.January, 2024)
        spec = _spec()
        wrong_curve = ql.YieldTermStructureHandle(
            ql.FlatForward(ql.Date(2, ql.January, 2023), 0.04, ql.Actual365Fixed()))
        with pytest.raises(ValueError, match="reference date differs from as-of"):
            price_multileg_swaption(replace(spec, discount_curve=wrong_curve))
