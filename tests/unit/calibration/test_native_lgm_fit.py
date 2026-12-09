"""Native surface/target receipts, checked against independent QL instruments."""
from dataclasses import replace
from datetime import date
from math import exp, sqrt

import QuantLib as ql
import pytest

from ingot.calibration.native_lgm_fit import (
    LgmFitRecipe, fit_native_lgm, resolve_native_swaption_targets,
)
from ingot.calibration.swaption_surface import SwaptionVolRecipe
from ingot.calibration.swaption_targets import (
    SwapIndexCalibrationConvention, SwaptionCalibrationTarget,
)
from ingot.curve_views import ContinuousCurveView
from ingot.market_builders.helper_ql_state import source_curve_ql_state

ASOF = date(2024, 1, 31)


def curve(rate, basis, label):
    ql_dc = ql.Actual360() if basis == 360 else ql.Actual365Fixed()
    ql_curve = ql.FlatForward(ql.Date.from_date(ASOF), rate, ql_dc)
    view = ContinuousCurveView(
        reference_date=ASOF, day_counter="ACT/360" if basis == 360 else "ACT/365F",
        interpolation="FlatForward", horizon=40.0, provenance=label,
        time_from_date=lambda day: (day - ASOF).days / basis,
        _discount_time=lambda t: exp(-rate * t),
        interpolation_knots=((0., 1.), (40., exp(-40. * rate))),
    )
    return ql_curve, view


def term_surface(quote_type, projection="at_par"):
    short = SwapIndexCalibrationConvention(
        swap_index_name="EUR-CMS-1Y", floating_index_name="EUR-EURIBOR-3M",
        fixed_frequency="1Y", fixed_day_count="ACT/365F",
        discount_curve_id="d", projection_curve_id="p3", coupon_projection=projection,
    )
    long = SwapIndexCalibrationConvention(
        swap_index_name="EUR-CMS-30Y", floating_index_name="EUR-EURIBOR-6M",
        fixed_frequency="1Y", fixed_day_count="ACT/365F",
        discount_curve_id="d", projection_curve_id="p6", coupon_projection=projection,
    )
    vols = ((.006, .007), (.0065, .0075)) if quote_type == "Normal" else (
        (.22, .24), (.23, .25))
    return SwaptionVolRecipe(
        surface_id="euro", asof=ASOF, option_tenors=("1Y", "2Y"),
        swap_tenors=("1Y", "5Y"), volatilities=vols,
        short_index=short, long_index=long, calendar="TARGET",
        business_day_convention="ModifiedFollowing", day_count="ACT/360",
        quote_type=quote_type, extrapolate=True,
        tenor_shifts=(.03, .05) if quote_type == "ShiftedLognormal" else (),
    )


@pytest.mark.parametrize("quote_type", ["Normal", "Lognormal", "ShiftedLognormal"])
@pytest.mark.parametrize("projection", ["indexed", "at_par"])
def test_native_term_fit_surface_premium_and_model_clocks(quote_type, projection):
    source = term_surface(quote_type, projection)
    recipe = LgmFitRecipe(
        model_id="eur-lgm", surface=source,
        targets=(
            SwaptionCalibrationTarget(target_id="short", expiry="1Y", term="1Y"),
            SwaptionCalibrationTarget(target_id="dated", expiry=date(2026, 1, 30),
                                      term=date(2031, 3, 19), payer=False),
        ),
        kappa=.03, model_day_count="ACT/360",
    )
    shifted = quote_type == "ShiftedLognormal"
    qd, d = curve(.019, 360, "discount")
    q3, p3 = curve(-.006 if shifted else .026, 365, "three-month")
    q6, p6 = curve(-.004 if shifted else .028, 365, "six-month")
    fit = fit_native_lgm(recipe, {"d": d, "p3": p3, "p6": p6})
    assert fit.model_id == "eur-lgm"
    assert fit.surface_id == source.surface_id
    assert fit.surface_digest == source.source_digest
    assert tuple(key for key, _ in fit.curve_dependencies) == ("d", "p3", "p6")
    assert len(fit.alpha_values) == 2
    assert fit.alpha_times == (fit.residuals[0].target.instrument.expiry_time,)
    assert fit.parameters.model_day_counter == "ACT/360"
    assert max(abs(row.price_residual) for row in fit.residuals) < 1e-10
    assert max(abs(row.volatility_residual) for row in fit.residuals) < 2e-6
    independent = ql.SwaptionVolatilityMatrix(
        ql.Date.from_date(ASOF), ql.TARGET(), ql.ModifiedFollowing,
        [ql.Period("1Y"), ql.Period("2Y")], [ql.Period("1Y"), ql.Period("5Y")],
        [[ql.QuoteHandle(ql.SimpleQuote(vol)) for vol in row] for row in source.volatilities],
        ql.Actual360(), True, ql.Normal if quote_type == "Normal" else ql.ShiftedLognormal,
        [list(source.tenor_shifts)]*2 if shifted else [],
    )
    independent.enableExtrapolation()
    with source_curve_ql_state(ASOF, at_par_coupons=projection == "at_par"):
        for residual in fit.residuals:
            row = residual.target
            inst = row.instrument
            is_short = row.target_id == "short"
            qprojection = q3 if is_short else q6
            index = (ql.Euribor3M if is_short else ql.Euribor6M)(ql.YieldTermStructureHandle(qprojection))
            qexpiry = ql.Date.from_date(inst.quote.expiry)
            qend = ql.Date.from_date(inst.quote.swap_end)
            qtype = ql.Normal if quote_type == "Normal" else ql.ShiftedLognormal
            # Independent native QL swaption helper and market premium.
            helper = ql.SwaptionHelper(
                qexpiry, qend, ql.QuoteHandle(ql.SimpleQuote(row.source_volatility)),
                index, ql.Period("1Y"), ql.Actual365Fixed(), ql.Actual360(),
                ql.YieldTermStructureHandle(qd), ql.BlackCalibrationHelper.PriceError,
                ql.nullDouble(), 1., qtype, row.source_shift,
            )
            native = helper.swaption().underlying()
            assert inst.quote.swap_start == native.startDate().to_date()
            assert inst.quote.swap_end == native.maturityDate().to_date()
            assert inst.forward == pytest.approx(native.fairRate(), abs=2e-13)
            assert inst.annuity == pytest.approx(abs(native.fixedLegBPS()) / 1e-4, abs=2e-13)
            assert inst.target_price == pytest.approx(helper.marketValue(), abs=2e-13)
            assert inst.quote_expiry_time == (inst.quote.expiry - ASOF).days / 365
            assert inst.expiry_time == (inst.quote.expiry - ASOF).days / 360
            surface_expiry = ql.Date.from_date(row.surface_expiry)
            expected = independent.volatility(
                independent.timeFromReference(surface_expiry), row.surface_term_years, 0.0)
            assert row.source_volatility == pytest.approx(expected, abs=1e-14)
            if shifted:
                assert inst.forward < 0.
                assert row.source_shift == pytest.approx(independent.shift(
                    independent.timeFromReference(surface_expiry), row.surface_term_years), abs=1e-14)
            else:
                assert row.source_shift == 0.
    last = fit.residuals[1].target.instrument.floating_schedule[-1]
    if projection == "indexed":
        assert last.projection_maturity_date == last.index_maturity_date
    else:
        assert last.projection_maturity_date != last.index_maturity_date


@pytest.mark.parametrize("averaging", ["compound", "simple_telescopic"])
def test_overnight_short_and_long_spot_lags_are_independent(averaging):
    short = SwapIndexCalibrationConvention(
        swap_index_name="USD-CMS-FEDFUNDS-1Y", floating_index_name="USD-FEDFUNDS",
        fixed_frequency="1Y", fixed_day_count="ACT/360", discount_curve_id="d",
        projection_curve_id="p", settlement_days=1, averaging_method=averaging,
    )
    long = replace(short, swap_index_name="USD-CMS-FEDFUNDS-30Y", settlement_days=3)
    surface = SwaptionVolRecipe(
        surface_id="usd", asof=ASOF, option_tenors=("1Y", "2Y"), swap_tenors=("1Y", "5Y"),
        volatilities=((.009, .010), (.0095, .011)), short_index=short, long_index=long,
        calendar="US", business_day_convention="Following", day_count="ACT/365F",
        quote_type="Normal",
    )
    recipe = LgmFitRecipe(
        model_id="usd-lgm", surface=surface, kappa=.04, model_day_count="ACT/360",
        targets=(SwaptionCalibrationTarget(target_id="short", expiry="1Y", term="1Y"),
                 SwaptionCalibrationTarget(target_id="long", expiry="2Y", term="5Y")),
        premium_day_count="ACT/365F",
    )
    qd, d = curve(.02, 360, "discount")
    qp, p = curve(.025, 365, "projection")
    with source_curve_ql_state(ASOF, at_par_coupons=True):
        fit = fit_native_lgm(recipe, {"d": d, "p": p})
        index = ql.FedFunds(ql.YieldTermStructureHandle(qp))
        cal = index.fixingCalendar()
        q_averaging = ql.RateAveraging.Compound if averaging == "compound" else ql.RateAveraging.Simple
        for lag, residual in zip((1, 3), fit.residuals, strict=True):
            inst = residual.target.instrument
            expiry = ql.Date.from_date(inst.quote.expiry)
            start = cal.advance(expiry, lag, ql.Days, index.businessDayConvention())
            assert inst.quote.swap_start == start.to_date()
            schedule = ql.Schedule(
                start, ql.Date.from_date(inst.quote.swap_end), ql.Period("1Y"), cal,
                index.businessDayConvention(), index.businessDayConvention(),
                ql.DateGeneration.Forward, False,
            )
            swap = ql.OvernightIndexedSwap(
                ql.Swap.Receiver, [1.0], schedule, inst.forward, index.dayCounter(),
                [1.0], schedule, index, 0., 0, ql.Following, ql.NullCalendar(), True,
                q_averaging,
            )
            swap.setPricingEngine(ql.DiscountingSwapEngine(ql.YieldTermStructureHandle(qd)))
            option = ql.Swaption(swap, ql.EuropeanExercise(expiry))
            option.setPricingEngine(ql.BachelierSwaptionEngine(
                ql.YieldTermStructureHandle(qd),
                ql.QuoteHandle(ql.SimpleQuote(residual.target.source_volatility)),
                ql.Actual365Fixed(),
            ))
            assert inst.forward == pytest.approx(swap.fairRate(), abs=2e-13)
            assert inst.target_price == pytest.approx(option.NPV(), abs=2e-13)
            assert abs(residual.price_residual) < 1e-10


def test_native_surface_rejects_invalid_matrix_and_dependency_bindings():
    source = term_surface("Normal")
    recipe = LgmFitRecipe(
        model_id="m", surface=source, targets=(
            SwaptionCalibrationTarget(target_id="s", expiry="1Y", term="1Y"),
            SwaptionCalibrationTarget(target_id="l", expiry="2Y", term="5Y"),
        ), kappa=.03, model_day_count="ACT/365F",
    )
    _, d = curve(.02, 360, "discount")
    _, p = curve(.025, 365, "projection")
    with pytest.raises(ValueError, match="rectangular"):
        replace(source, volatilities=((.006,), (.007,)))
    with pytest.raises(ValueError, match="missing selected calibration curve"):
        resolve_native_swaption_targets(recipe, {"d": d, "p3": p})
    with pytest.raises(ValueError, match="unique resolved helper expiries"):
        resolve_native_swaption_targets(replace(recipe, targets=(
            recipe.targets[0], replace(recipe.targets[1], expiry="1Y"),
        )), {"d": d, "p3": p, "p6": p})
    split_discount = replace(source, long_index=replace(source.long_index, discount_curve_id="d2"))
    with pytest.raises(ValueError, match="common selected discount"):
        fit_native_lgm(replace(recipe, surface=split_discount), {"d": d, "d2": d, "p3": p, "p6": p})

@pytest.mark.parametrize("quote_type", ["Normal", "Lognormal"])
def test_native_atm_surface_rejects_off_atm_strike(quote_type):
    surface = term_surface(quote_type)
    target = SwaptionCalibrationTarget(target_id="off-atm", expiry="1Y", term="5Y", strike=.06)
    recipe = LgmFitRecipe(model_id="off-atm", surface=surface, targets=(target,),
                          kappa=.03, model_day_count="ACT/360")
    _, d=curve(.019,360,"discount")
    _, p3=curve(.026,365,"three-month")
    _, p6=curve(.028,365,"six-month")
    with pytest.raises(ValueError, match="off-ATM"):
        resolve_native_swaption_targets(recipe,{"d":d,"p3":p3,"p6":p6})


def test_shifted_surface_rejects_missing_negative_and_other_type_shift_data():
    source = term_surface("ShiftedLognormal")
    for shifts in ((), (.03,), (-.01, .05), (float("nan"), .05)):
        with pytest.raises(ValueError, match="shift"):
            replace(source, tenor_shifts=shifts)
    with pytest.raises(ValueError, match="shift quotes"):
        replace(source, quote_type="Lognormal")
