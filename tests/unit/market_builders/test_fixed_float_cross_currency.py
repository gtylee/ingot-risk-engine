from datetime import date

import QuantLib as ql

from ingot.market_builders.fixed_float_cross_currency import (
    FixedFloatCCSQuote, bootstrap_fixed_float_ccs_curve,
)


def _build(rate: float):
    asof = ql.Date(5, ql.February, 2016)
    ql.Settings.instance().evaluationDate = asof
    cal = ql.JointCalendar(
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom(), ql.Turkey())
    usd = ql.FlatForward(asof, 0.02, ql.Actual365Fixed())
    usd.enableExtrapolation()
    index = ql.USDLibor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(usd))
    return bootstrap_fixed_float_ccs_curve(
        curve_id="TRY-IN-USD", asof=asof,
        quotes=(FixedFloatCCSQuote("CC_FIX_FLOAT_SWAP/RATE/USD/3M/TRY/1Y/2Y",
                                   ql.Period(2, ql.Years), rate),),
        spot=2.9, fixed_currency="TRY", float_currency="USD",
        fixed_frequency=ql.Annual, fixed_day_counter=ql.Actual360(),
        fixed_convention=ql.Following, payment_calendar=cal, settlement_days=2,
        float_index=index, float_projection_curve=usd, float_discount_curve=usd,
        curve_day_counter=ql.Actual365Fixed(), base_currency="TRY")


def test_fixed_float_helper_calibrates_and_quote_bump_moves_pillar():
    base = _build(0.105)
    bumped = _build(0.1051)
    pillar = ql.Date(9, ql.February, 2018)
    assert base.pillars == (date(2018, 2, 9),)
    assert abs(base.curve.discount(pillar) - 0.8) > 1e-3
    assert bumped.curve.discount(pillar) < base.curve.discount(pillar)
    assert base.helper_cashflows[0].helper_type == "XCCY Fix-Float Swap"
    assert len(base.helper_cashflows[0].cashflows) > 4
    assert base.helper_cashflows[0].cashflows[0].currency == "TRY"
