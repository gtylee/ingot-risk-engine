from datetime import date

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_instruments import (
    _curve_view,
)
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError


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
