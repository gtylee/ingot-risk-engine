from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _curve_view, _target_curve_query_dates, _target_schedule,
)
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.market_builders.helper_ql_state import source_curve_ql_state


ASOF = ql.Date(5, 2, 2016)
DATES = (ASOF, ql.Date(5, 2, 2017), ql.Date(5, 2, 2019), ql.Date(5, 2, 2022))
SOURCE_HASHES = (("marketDataFile", "a" * 64), ("curveConfigFile", "b" * 64))


def _discount_curve():
    return ql.DiscountCurve(
        DATES, (1.0, 0.991, 0.963, 0.91), ql.Actual360(), ql.TARGET())


def test_ccs_calibration_curve_uses_shared_exact_curve_view_with_source_role():
    curve = _discount_curve()
    view = _curve_view(curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="projection")
    same_as_discount = _curve_view(
        curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="discount")

    assert view.interpolation == "LogLinearDiscount"
    assert view.day_counter == "ACT/360"
    assert view.reference_date == date(2016, 2, 5)
    assert view.provenance != same_as_discount.provenance
    for value_date in (date(2016, 8, 17), date(2018, 6, 15), date(2021, 7, 7)):
        qdate = ql.Date(value_date.day, value_date.month, value_date.year)
        assert view.discount_date(value_date) == pytest.approx(
            curve.discount(qdate), rel=1e-12, abs=1e-14)


def test_ccs_calibration_curve_rejects_non_loglinear_node_semantics():
    curve = ql.ZeroCurve(DATES, (0.0, 0.011, 0.019, 0.025),
                         ql.Actual360(), ql.TARGET())
    with pytest.raises(ExposureCcsMarketError, match="not log-linear discount"):
        _curve_view(curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="projection")


def test_ccs_calibration_curve_preserves_explicit_source_extrapolation():
    curve = _discount_curve()
    curve.enableExtrapolation()
    through = date(2022, 2, 9)
    view = _curve_view(
        curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="projection",
        through_date=through,
    )
    qdate = ql.Date(through.day, through.month, through.year)

    assert view.extrapolation_policy == "source-extrapolation-enabled"
    assert view.horizon == pytest.approx(
        curve.dayCounter().yearFraction(curve.referenceDate(), qdate), abs=1e-14)
    assert view.discount_date(through) == pytest.approx(
        curve.discount(qdate, True), rel=1e-12, abs=1e-14)


def test_ccs_calibration_curve_rejects_required_extrapolation_when_source_disables_it():
    curve = _discount_curve()
    within_source = _curve_view(
        curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="projection",
        through_date=date(2021, 7, 7),
    )
    assert within_source.extrapolation_policy == "source-bounded"
    with pytest.raises(ExposureCcsMarketError, match="requested horizon exceeds the source curve"):
        _curve_view(
            curve, "Yield/GBP/GBP6M", SOURCE_HASHES, role="projection",
            through_date=date(2022, 2, 9),
        )


def test_selected_target_curve_horizon_includes_index_dates_after_swap_end():
    request = SimpleNamespace(factor="IR:GBP")
    target = SimpleNamespace(
        term=SimpleNamespace(source="29Y"),
        expiry=SimpleNamespace(source="1Y"),
        strike_kind="ATM",
        ordinal=1,
    )

    class Surface:
        def optionDateFromTenor(self, _period):
            return ql.Date(6, 2, 2017)

    surface = SimpleNamespace(
        short_swap_index_base="GBP-LIBOR-6M",
        swap_index_base="GBP-LIBOR-6M",
        surface=Surface(),
    )
    conventions = ET.fromstring(
        "<Root>"
        "<SwapIndex><Id>GBP-LIBOR-6M</Id><Conventions>GBP_SWAP</Conventions></SwapIndex>"
        "<Swap><Id>GBP_SWAP</Id><Index>GBP-LIBOR-6M</Index>"
        "<FixedFrequency>Annual</FixedFrequency><FixedDayCounter>A365</FixedDayCounter></Swap>"
        "</Root>"
    )
    asof = date(2016, 2, 5)
    with source_curve_ql_state(asof, at_par_coupons=True):
        schedule = _target_schedule(request, target, surface, conventions, asof)
        required_dates = _target_curve_query_dates(schedule)

    assert max(required_dates) > date(
        schedule.end.year(), schedule.end.month(), schedule.end.dayOfMonth())
    assert required_dates[-1] == date(2046, 2, 7)


@pytest.mark.parametrize("vol_type", ["Normal", "Lognormal"])
@pytest.mark.parametrize("explicit_expiry", [None, date(2024, 4, 2)])
def test_selected_helper_exercise_and_price_clock_are_not_surface_conventions(
        vol_type, explicit_expiry):
    """Independent QL helper, differing surface/index EOM rules and three clocks."""
    from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import _instrument_for_target
    from ingot.adapters.market_inputs.exposure_ccs_target_volatility import target_volatility
    from ingot.conventions.indices import make_index

    asof = date(2024, 1, 31)
    q_asof = ql.Date.from_date(asof)
    reference = "SwaptionVolatility/EUR/TEST"
    request = SimpleNamespace(factor="IR:EUR", family="IR",
                              surface=SimpleNamespace(object_reference=reference))
    target = SimpleNamespace(term=SimpleNamespace(source="5Y"),
                             expiry=SimpleNamespace(source="2M"), strike_kind="ATM",
                             ordinal=1, expiry_date=explicit_expiry)
    request.targets = [target]
    ql_vol_type = ql.Normal if vol_type == "Normal" else ql.ShiftedLognormal
    base_vol = 0.01 if vol_type == "Normal" else 0.2
    matrix = [[base_vol, base_vol * 1.1], [base_vol * 1.2, base_vol * 1.4]]
    surface = SimpleNamespace(
        short_swap_index_base="EUR-CMS-1Y", swap_index_base="EUR-CMS-30Y",
        quote_type=vol_type, source_sha256=SOURCE_HASHES,
        surface=ql.SwaptionVolatilityMatrix(
            q_asof, ql.TARGET(), ql.Following,
            [ql.Period("2M"), ql.Period("6M")],
            [ql.Period("1Y"), ql.Period("5Y")],
            [[ql.QuoteHandle(ql.SimpleQuote(v)) for v in row] for row in matrix],
            ql.Actual360(),
            True, ql_vol_type),
    )
    conventions = ET.fromstring(
        "<Root><SwapIndex><Id>EUR-CMS-30Y</Id><Conventions>TEST_SWAP</Conventions></SwapIndex>"
        "<Swap><Id>TEST_SWAP</Id><Index>EUR-EURIBOR-6M</Index>"
        "<FixedFrequency>Annual</FixedFrequency><FixedDayCounter>A365</FixedDayCounter></Swap>"
        "</Root>"
    )
    q_dates = [q_asof, ql.Date(31, 1, 2026), ql.Date(31, 1, 2034)]
    q_discount = ql.DiscountCurve(q_dates, [1., 0.95, 0.8], ql.Actual360(), ql.TARGET())
    q_projection = ql.DiscountCurve(q_dates, [1., 0.94, 0.79], ql.Actual365Fixed(), ql.TARGET())
    discount = _curve_view(q_discount, "Yield/EUR/D", SOURCE_HASHES, role="discount")
    projection = _curve_view(q_projection, "Yield/EUR/P", SOURCE_HASHES, role="projection")

    with source_curve_ql_state(asof, at_par_coupons=True):
        schedule = _target_schedule(request, target, surface, conventions, asof)
        surface_date = surface.surface.optionDateFromTenor(ql.Period("2M"))
        assert surface_date == ql.Date(2, 4, 2024)
        expected = ql.Date(28, 3, 2024) if explicit_expiry is None else surface_date
        assert schedule.expiry == expected
        vol, = target_volatility(request, {reference: surface}, {}, asof, conventions)
        assert vol == pytest.approx(matrix[0][1])
        instrument, _ = _instrument_for_target(
            request, target, surface, vol, discount, projection, "Yield/EUR/P",
            conventions, asof, resolved_schedule=schedule)
        index = make_index("EUR-EURIBOR-6M", forwarding_curve=q_projection)
        helper_coordinates = ql.Period("2M") if explicit_expiry is None else expected
        helper = ql.SwaptionHelper(
            helper_coordinates, ql.Period("5Y"), ql.QuoteHandle(ql.SimpleQuote(vol)),
            index, ql.Period("1Y"), ql.Actual365Fixed(), ql.Actual360(),
            ql.YieldTermStructureHandle(q_discount), ql.BlackCalibrationHelper.PriceError,
            ql.nullDouble(), 1.0, ql_vol_type)
        assert helper.swaptionExpiryDate() == expected
        assert instrument.forward == pytest.approx(helper.swaptionStrike(), abs=2e-14)
        assert instrument.target_price == pytest.approx(helper.marketValue(), abs=2e-14)
        assert instrument.quote_expiry_time == pytest.approx(
            ql.Actual365Fixed().yearFraction(q_asof, expected))
        assert instrument.expiry_time == pytest.approx(ql.Actual360().yearFraction(q_asof, expected))


def test_selected_overnight_swap_index_does_not_use_term_helper():
    request = SimpleNamespace(factor="IR:USD")
    target = SimpleNamespace(term=SimpleNamespace(source="5Y"),
                             expiry=SimpleNamespace(source="1Y"), strike_kind="ATM")
    surface = SimpleNamespace(short_swap_index_base="USD-CMS-1Y", swap_index_base="USD-CMS-30Y")
    conventions = ET.fromstring(
        "<Root><SwapIndex><Id>USD-CMS-30Y</Id><Conventions>TEST_OIS</Conventions></SwapIndex>"
        "<OIS><Id>TEST_OIS</Id><Index>USD-SOFR</Index></OIS></Root>")
    with pytest.raises(ExposureCcsMarketError, match="overnight swap-index calibration"):
        _target_schedule(request, target, surface, conventions, date(2024, 1, 31))
