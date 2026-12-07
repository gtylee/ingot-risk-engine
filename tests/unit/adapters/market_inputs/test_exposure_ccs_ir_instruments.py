from datetime import date
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _curve_view, _target_curve_query_dates, _target_schedule,
)
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_yield_helpers import source_curve_ql_state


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
